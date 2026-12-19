import numpy as np
import pytest

from automix.analysis import tagger as tg
from automix.analysis.tagger import AudioTagger, log_mel, windows
from automix.audio import io as aio
from test_analysis import drums

MODELS = tg.MODELS_DIR
REFERENCE = MODELS / "efficientat_reference.npz"
needs_reference = pytest.mark.skipif(not REFERENCE.exists(), reason="tagger artefacts not built")


@pytest.fixture(scope="module")
def ref():
    return np.load(REFERENCE)


@needs_reference
def test_numpy_mel_matches_torch(ref):
    """The numpy front end must reproduce EfficientAT's torch preprocessing."""
    mel = log_mel(ref["wave"], AudioTagger().basis)
    assert mel.shape == ref["mel"].shape
    assert np.abs(mel - ref["mel"]).max() < 1e-3


@pytest.mark.parametrize("model", ["mn04_as", "mn10_as"])
def test_onnx_matches_torch(ref, model):
    pytest.importorskip("onnxruntime")
    tagger = AudioTagger(model)
    if not (tagger.available and REFERENCE.exists()):
        pytest.skip("tagger model not built")
    probs = tagger.predict(log_mel(ref["wave"], tagger.basis))
    assert probs.shape == (527,)
    assert np.abs(probs - ref[f"probs_{model}"]).max() < 1e-3


@pytest.mark.parametrize("model,dim", [("mn04_as", 384), ("mn10_as", 960)])
def test_features_return_probs_and_embedding(ref, model, dim):
    """The embedding our trained heads read matches torch, averaged like probabilities()."""
    pytest.importorskip("onnxruntime")
    tagger = AudioTagger(model)
    if not (tagger.available and f"embedding_{model}" in ref):
        pytest.skip("embedding export not built")
    probs, emb = tagger.features(ref["wave"])
    assert emb.shape == (dim,) and probs.shape == (527,)
    want = ref[f"embedding_{model}"]
    assert np.abs(emb - want).max() / np.abs(want).max() < 1e-3
    assert np.abs(probs - tagger.probabilities(ref["wave"])).max() < 1e-6


def test_mel_handles_tiny_clips():
    basis = np.ones((128, 513), np.float32) / 513
    assert log_mel(np.zeros(100, np.float32), basis).shape[0] == 128


def test_windows_spread_over_long_tracks():
    sr = 1000
    assert len(windows(np.zeros(5 * sr), sr)) == 1
    parts = windows(np.arange(100 * sr, dtype=np.float32), sr)
    assert len(parts) == 3 and all(len(p) == 10 * sr for p in parts)
    assert parts[0][0] == 0 and parts[-1][-1] == 100 * sr - 1


class _Labels(AudioTagger):
    """Real label set, no model: for testing the class -> UI mapping."""

    def __init__(self):
        super().__init__("mn10_as")


def _probs(tagger, **named):
    p = np.full(len(tagger.labels), 0.01, np.float32)
    for name, value in named.items():
        p[tagger.index[name.replace("_", " ")]] = value
    return p


@needs_reference
def test_interpret_maps_audioset_to_ui_keys():
    t = _Labels()
    p = _probs(t, **{"Hip hop music": 0.8, "Rapping": 0.7, "Drum machine": 0.6,
                     "Synthesizer": 0.4, "Pop music": 0.2, "Angry music": 0.3})
    tags = t.interpret(p)
    assert tags.genre == "hiphop" and tags.genre_top3[1]["genre"] == "pop"
    assert 0 < tags.genre_confidence <= 1
    assert tags.has_vocals and tags.vocal_confidence == pytest.approx(0.7)
    assert tags.dominant_instrument == "Drum Machine"
    assert [i["instrument"] for i in tags.instruments_top3[:2]] == ["Drum Machine", "Synthesizer"]
    assert tags.mood == "angry"
    assert tags.tags[0] == "Hip hop music" and "Music" not in tags.tags
    assert tags.tagger == "efficientat-mn10_as"


@needs_reference
def test_interpret_quiet_signal_is_neutral_and_instrumental():
    t = _Labels()
    tags = t.interpret(_probs(t, **{"Ambient music": 0.3}))
    assert tags.genre == "ambient" and tags.mood == "neutral"
    assert not tags.has_vocals and tags.dominant_instrument is None


class FakeTagger:
    model = version = "fake"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def tag(self, wave):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        assert wave.ndim == 1 and len(wave) > tg.SR  # mono at the tagger's rate
        t = _Labels()
        return t.interpret(_probs(t, **{"Techno": 0.9}))


def _upload(client):
    x, _ = drums(124, seconds=8)
    data = aio.encode(aio.from_array(np.stack([x, x], 1), 22050), "wav")
    return client.post("/v1/files", files={"file": ("beat.wav", data, "audio/wav")},
                       headers={"X-Client-Id": "dj"}).json()["file_id"]


@needs_reference
def test_analysis_includes_tags_and_caches_per_model(make_client):
    fake = FakeTagger()
    client = make_client(tagger=fake)
    file_id = _upload(client)
    body = client.post("/v1/analysis", json={"file_id": file_id}).json()
    assert body["genre"] == "edm" and body["analyzer_version"] == "dsp-1+fake"
    assert {"mood", "has_vocals", "instruments_top3", "tag_scores"} <= body.keys()
    assert client.post("/v1/analysis", json={"file_id": file_id}).json()["cached"]
    assert fake.calls == 1
    assert client.get("/health").json()["capabilities"]["tagging"] is True


def test_tagger_failure_keeps_core_analysis(make_client):
    client = make_client(tagger=FakeTagger(fail=True))
    body = client.post("/v1/analysis", json={"file_id": _upload(client)}).json()
    assert body["bpm"] > 0 and "genre" not in body
