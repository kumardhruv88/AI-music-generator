import httpx
import pytest

from automix.ai.providers import RetryableProviderError
from automix.music.beatbank import BeatBankProvider, score
from automix.music.schemas import MusicRequest
from test_api import wait_for

BEATS = [
    {"id": "trap-dark-0", "genre": "trap", "mood": "dark and moody", "bpm": 142,
     "key": "F minor", "caption": "dark trap beat, hard 808 bass, rolling hi-hats",
     "file": "trap-dark-0.mp3", "duration": 30, "seed": 1},
    {"id": "lofi-chill-0", "genre": "lo-fi hip hop", "mood": "chill and relaxed", "bpm": 80,
     "key": "C major", "caption": "chill lo-fi hip hop, mellow Rhodes, vinyl crackle",
     "file": "lofi-chill-0.mp3", "duration": 30, "seed": 2},
    {"id": "lofi-sad-1", "genre": "lo-fi hip hop", "mood": "emotional and sad", "bpm": 74,
     "key": "A minor", "caption": "sad lo-fi hip hop, soft piano", "file": "lofi-sad-1.mp3",
     "duration": 30, "seed": 3},
    {"id": "house-up-0", "genre": "house", "mood": "uplifting and energetic", "bpm": 124,
     "key": "A minor", "caption": "uplifting house, piano stabs", "file": "house-up-0.mp3",
     "duration": 30, "seed": 4},
]


def bank(log=None, manifest_status=200):
    def handler(request: httpx.Request):
        if log is not None:
            log.append(str(request.url))
        if request.url.path.endswith("manifest.json"):
            return httpx.Response(manifest_status, json={"beats": BEATS})
        return httpx.Response(200, content=b"ID3fake-mp3")
    return BeatBankProvider("https://bank.example/beats", transport=httpx.MockTransport(handler))


def req(caption, lyrics="[Instrumental]", **kw):
    return MusicRequest(caption=caption, lyrics=lyrics, duration=30, **kw)


@pytest.mark.parametrize(("caption", "expected"), [
    ("Lo-fi hip hop beat at 80 BPM in C major, dusty drums, mellow Rhodes", "lofi-chill-0"),
    ("a sad lofi beat with soft piano", "lofi-sad-1"),
    ("Dark UK trap with sliding 808s", "trap-dark-0"),
    ("deep house groove for a summer party", "house-up-0"),
])
def test_picks_the_closest_beat(caption, expected):
    assert bank().pick(req(caption))["id"] == expected


def test_tempo_breaks_ties_within_a_genre():
    p = bank()
    assert p.pick(req("lo-fi beat", bpm=74))["id"] == "lofi-sad-1"
    assert p.pick(req("lo-fi beat", bpm=82))["id"] == "lofi-chill-0"


def test_genre_outweighs_tempo():
    assert score(BEATS[0], "trap beat", 80, None) > score(BEATS[1], "trap beat", 80, None)


def test_generate_downloads_the_file_and_marks_it_a_closest_match():
    log = []
    out = bank(log).generate(req("chill lofi study beat"), lambda f, s: None)
    assert log == ["https://bank.example/beats/manifest.json",
                   "https://bank.example/beats/lofi-chill-0.mp3"]
    assert out.audio == b"ID3fake-mp3" and out.ext == "mp3" and out.provider == "beatbank"
    assert out.bpm == 80 and out.key_scale == "C major" and out.extra["closest_match"]


def test_manifest_is_cached():
    log = []
    p = bank(log)
    p.pick(req("trap"))
    p.pick(req("house"))
    assert log.count("https://bank.example/beats/manifest.json") == 1


def test_songs_with_lyrics_are_passed_on():
    with pytest.raises(RetryableProviderError):
        bank().generate(req("pop song", lyrics="[verse]\nhello"), lambda f, s: None)


def test_unreachable_bank_is_retryable():
    with pytest.raises(RetryableProviderError):
        bank(manifest_status=503).pick(req("trap"))


def test_generate_job_reports_the_bank(make_client):
    from automix.music.providers import HFSpaceAceStepProvider

    def down(request):
        return httpx.Response(503, text="no gpu")

    client = make_client(music_providers=[
        HFSpaceAceStepProvider("t", transport=httpx.MockTransport(down)), bank()])
    job = client.post("/v1/jobs", json={"type": "generate", "params": {
        "prompt": "chill lofi hip hop beat with Rhodes", "duration": 30}}).json()
    out = wait_for(client, job["job_id"])
    assert out["status"] == "succeeded", out
    assert out["result"]["provider"] == "beatbank"
    assert "beat bank" in out["result"]["message"]
