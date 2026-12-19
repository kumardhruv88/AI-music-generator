import json

import httpx
import numpy as np
import pytest

from automix.ai.providers import RetryableProviderError
from automix.audio import io as aio
from automix.db import Database
from automix.errors import AppError, ProviderError
from automix.separation import (
    ACCOMPANIMENT,
    STEMS,
    FalDemucsSeparator,
    MockSeparator,
    SeparationService,
    stem_cache_key,
)
from automix.storage import FileService, LocalBlobStore

SR = 44100


def song(seconds=3.0):
    t = np.arange(int(seconds * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * 80 * t) + 0.2 * np.sin(2 * np.pi * 440 * t) \
        + 0.1 * np.sin(2 * np.pi * 5000 * t)
    return aio.encode(aio.from_array(np.stack([x, x], 1), SR), "wav")


@pytest.fixture
def files(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'db.sqlite'}")
    db.create_all()
    return db, FileService(db, LocalBlobStore(tmp_path / "blobs"))


class CountingSeparator(MockSeparator):
    calls: int = 0

    def separate(self, audio, ext, progress=lambda p, s: None):
        self.calls += 1
        return super().separate(audio, ext, progress)


# --- mock -------------------------------------------------------------------------------

def test_mock_stems_sum_back_to_the_input():
    data = song()
    result = MockSeparator().separate(data, "wav")
    assert set(result.stems) == set(STEMS)
    total = sum(aio.decode(b).samples for b, _ in result.stems.values())
    assert np.allclose(total, aio.decode(data).samples, atol=1e-3)


# --- fal --------------------------------------------------------------------------------

def fal_transport(log, *, final_status=200, body=None):
    polls = iter(["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])

    def handler(request: httpx.Request):
        log.append(request)
        url = str(request.url)
        if request.method == "POST":
            return httpx.Response(200, json={"status_url": "https://q/status",
                                             "response_url": "https://q/result"})
        if url == "https://q/status":
            return httpx.Response(200, json={"status": next(polls)})
        if url == "https://q/result":
            return httpx.Response(final_status, json=body if body is not None else {
                s: {"url": f"https://cdn/{s}.mp3"} for s in STEMS})
        return httpx.Response(200, content=b"ID3" + url.encode(),
                              headers={"content-type": "audio/mpeg"})
    return httpx.MockTransport(handler)


def test_fal_submits_data_uri_and_downloads_every_stem():
    log = []
    sep = FalDemucsSeparator("k", transport=fal_transport(log), sleep=lambda s: None)
    result = sep.separate(b"RIFFdata", "wav")
    submit = json.loads(log[0].content)
    assert log[0].headers["authorization"] == "Key k"
    assert submit["audio_url"].startswith("data:audio/wav;base64,")
    assert submit["model"] == "htdemucs" and submit["stems"] == list(STEMS)
    assert set(result.stems) == set(STEMS)
    assert result.stems["vocals"] == (b"ID3https://cdn/vocals.mp3", "mp3")


def test_fal_missing_stem_is_a_provider_error():
    sep = FalDemucsSeparator("k", transport=fal_transport([], body={"vocals": {"url": "u"}}),
                             sleep=lambda s: None)
    with pytest.raises(ProviderError, match="missing drums"):
        sep.separate(b"x", "wav")


def test_fal_server_error_is_retryable():
    sep = FalDemucsSeparator("k", transport=fal_transport([], final_status=503),
                             sleep=lambda s: None)
    with pytest.raises(RetryableProviderError):
        sep.separate(b"x", "wav")


# --- service and cache ------------------------------------------------------------------

def test_cache_key_depends_on_section_and_model():
    base = stem_cache_key("abc", 0, 30, "htdemucs")
    assert base == stem_cache_key("abc", 0.0, 30.0, "htdemucs")
    assert base != stem_cache_key("abc", 0, 31, "htdemucs")
    assert base != stem_cache_key("abc", 0, 30, "htdemucs_ft")
    assert base != stem_cache_key("abc", 0, None, "htdemucs")


def test_service_caches_stems_per_section(files):
    db, fs = files
    sep = CountingSeparator()
    service = SeparationService(db, fs, sep)
    source = fs.save_audio(song(), ext="wav", kind="upload")

    first = service.separate(source.id, start_s=0.5, end_s=2.5)
    again = service.separate(source.id, start_s=0.5, end_s=2.5)
    other = service.separate(source.id, start_s=0.0, end_s=1.0)

    assert sep.calls == 2
    assert not first.cached and again.cached and again.files == first.files
    assert other.files != first.files
    assert fs.get(first.files["vocals"]).kind == "stem"
    assert abs(fs.get(first.files["vocals"]).duration_s - 2.0) < 0.1


def test_deleted_stem_invalidates_cache(files):
    db, fs = files
    sep = CountingSeparator()
    service = SeparationService(db, fs, sep)
    source = fs.save_audio(song(), ext="wav", kind="upload")
    first = service.separate(source.id)
    fs.delete(first.files["drums"])
    second = service.separate(source.id)
    assert sep.calls == 2 and not second.cached


def test_accompaniment_is_drums_bass_other(files):
    db, fs = files
    service = SeparationService(db, fs, MockSeparator())
    data = song()
    stems = service.separate(fs.save_audio(data, ext="wav", kind="upload").id)
    backing = service.load(stems, ACCOMPANIMENT)
    vocals = service.load(stems, ("vocals",))
    original = aio.decode(data)
    n = min(original.frames, backing.frames)
    # mp3 round trip is lossy, so compare energy rather than samples
    recon = backing.samples[:n] + vocals.samples[:n]
    err = np.sqrt(np.mean((recon - original.samples[:n]) ** 2))
    assert err < 0.05


def test_unconfigured_service_is_503(files):
    db, fs = files
    with pytest.raises(AppError) as exc:
        SeparationService(db, fs, None).separate("nope")
    assert exc.value.status_code == 503


def test_build_separator_from_settings():
    from automix.container import build_separator
    from automix.settings import Settings

    def make(**kw):
        return build_separator(Settings(_env_file=None, **kw))

    assert make(fal_key=None) is None
    assert make(hf_token="hf", env="test") is None  # never calls a Space from tests
    hf = make(hf_token="hf", env="production")
    assert hf.name == "hfspace" and hf.model == "space:r3gm/Audio_separator"
    assert isinstance(make(separation_provider="fal", fal_key="k"), FalDemucsSeparator)
    assert make(separation_provider="fal", fal_key="k",
                demucs_model="htdemucs_ft").model == "htdemucs_ft"
    assert isinstance(make(separation_provider="mock", env="test"), MockSeparator)
    assert make(separation_provider="mock", env="production") is None
    assert make(separation_provider="none", fal_key="k") is None
