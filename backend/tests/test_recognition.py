import httpx
import numpy as np

from automix.audio import io as aio
from automix.recognition import (
    RapidShazam,
    RecognitionService,
    SpaceShazam,
    normalize_peak,
    parse_shazam,
)

SHAZAM = {
    "matches": [{"id": "1", "offset": 68.3}],
    "track": {
        "title": "Tum Hi Ho", "subtitle": "Arijit Singh",
        "url": "https://www.shazam.com/track/86954223/tum-hi-ho",
        "images": {"coverart": "https://img/cover.jpg", "coverarthq": "https://img/hq.jpg"},
        "sections": [{"type": "SONG", "metadata": [
            {"title": "Album", "text": "Aashiqui 2"}, {"title": "Released", "text": "2013"}]}],
        "hub": {
            "options": [{"caption": "OPEN IN", "actions": [
                {"uri": "intent://music.apple.com/in/album/x/123#Intent;end"}]}],
            "providers": [{"caption": "Open in Spotify", "actions": [
                {"uri": "spotify:search:Tum%20Hi%20Ho"}]}],
        },
    },
}


def test_parse_shazam_response():
    m = parse_shazam(SHAZAM).to_response()
    assert m["status"] == "found" and m["title"] == "Tum Hi Ho" and m["artist"] == "Arijit Singh"
    assert m["album"] == "Aashiqui 2" and m["release_date"] == "2013"
    assert m["cover"] == "https://img/hq.jpg"
    assert m["apple_music"] == "https://music.apple.com/in/album/x/123"
    assert m["spotify"] == "https://open.spotify.com/search/Tum%20Hi%20Ho"
    assert m["timecode"] == "1:08"


def test_no_track_means_no_match():
    assert parse_shazam({"matches": [], "tagid": "x"}) is None


def clip(seconds=6.0):
    t = np.arange(int(seconds * 44100)) / 44100
    return aio.encode(aio.from_array(0.3 * np.sin(2 * np.pi * 440 * t), 44100), "wav")


def shazam_transport(status=200, body=None, log=None):
    def handler(request):
        if log is not None:
            log.append(request)
        return httpx.Response(status, json=SHAZAM if body is None else body)
    return httpx.MockTransport(handler)


def test_recognize_endpoint(make_client):
    log = []
    client = make_client(recognizers=[RapidShazam("k", transport=shazam_transport(log=log))])
    res = client.post("/recognize", files={"file": ("audio.webm", clip(), "audio/wav")})
    assert res.status_code == 200, res.text
    assert res.json()["title"] == "Tum Hi Ho"
    sent = log[0]
    assert str(sent.url) == "https://shazam-song-recognition-api.p.rapidapi.com/recognize/file"
    assert sent.headers["x-rapidapi-key"] == "k"
    body = sent.content
    assert b'name="file"' in body and b"audio/mpeg" in body
    assert len(body) < 200_000  # a ~6 s mono mp3, not the raw upload


def test_not_found_and_quota(make_client):
    client = make_client(recognizers=[RapidShazam("k", transport=shazam_transport(
        body={"matches": []}))])
    res = client.post("/recognize", files={"file": ("a.wav", clip(), "audio/wav")})
    assert res.json()["status"] == "not_found"
    client = make_client(recognizers=[RapidShazam("k", transport=shazam_transport(429))])
    res = client.post("/recognize", files={"file": ("a.wav", clip(), "audio/wav")})
    assert res.status_code == 503 and res.json()["code"] == "QUOTA_EXCEEDED"


def test_too_short_and_unconfigured(make_client):
    client = make_client(recognizers=[RapidShazam("k", transport=shazam_transport())])
    res = client.post("/recognize", files={"file": ("a.wav", clip(1.0), "audio/wav")})
    assert res.status_code == 422
    res = make_client(recognizers=[]).post(
        "/recognize", files={"file": ("a.wav", clip(), "audio/wav")})
    assert res.status_code == 503


def test_health_reports_recognition(make_client):
    caps = make_client(recognizers=[RapidShazam("k")]).get("/health").json()["capabilities"]
    assert caps["recognition"] and caps["analysis"] and caps["mix"]


def test_clip_is_the_loudest_ten_seconds():
    import numpy as np
    import pytest

    from automix.audio import io as aio
    from automix.recognition import loudest_window

    sr = 8000
    quiet = np.zeros(3 * sr, np.float32)
    music = 0.3 * np.sin(2 * np.pi * 440 * np.arange(10 * sr) / sr).astype(np.float32)
    audio = aio.from_array(np.concatenate([quiet, music])[:, None], sr)
    assert loudest_window(audio, 10.0) == pytest.approx(3.0, abs=0.25)
    short = aio.from_array(music[: 5 * sr, None], sr)
    assert loudest_window(short, 10.0) == 0.0


SPACE_FOUND = {"status": "found", "title": "Tum Hi Ho", "artist": "Arijit Singh",
               "album": "Aashiqui 2", "cover": "https://img/c.jpg", "year": "2013",
               "spotify": "spotify:search:Tum%20Hi%20Ho", "apple_music": None,
               "shazam_url": "https://www.shazam.com/track/1", "score": 3, "source": "shazam"}


def space(handler):
    return SpaceShazam("https://space.example", transport=httpx.MockTransport(handler))


def test_space_recogniser_parses_the_original_response():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json=SPACE_FOUND)

    m = space(handler).recognize(b"mp3").to_response()
    assert seen["url"] == "https://space.example/recognize"
    assert m["title"] == "Tum Hi Ho" and m["artist"] == "Arijit Singh"
    assert m["release_date"] == "2013" and m["provider"] == "shazam-core"
    assert m["spotify"] == "https://open.spotify.com/search/Tum%20Hi%20Ho"


def test_space_failures_fall_through_to_the_next_provider():
    def down(request):
        raise httpx.ConnectError("asleep")

    assert space(down).recognize(b"x") is None
    assert space(lambda r: httpx.Response(503, text="building")).recognize(b"x") is None
    missing = httpx.Response(200, json={"status": "not_found"})
    assert space(lambda r: missing).recognize(b"x") is None

    class Backup:
        name = "backup"

        def recognize(self, mp3):
            return parse_shazam(SHAZAM)

    sr = 44100
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 4) / sr)).astype(np.float32)
    wav = aio.encode(aio.Audio(tone[:, None], sr), "wav")
    out = RecognitionService([space(down), Backup()]).recognize(wav, "clip.wav")
    assert out["status"] == "found" and out["title"] == "Tum Hi Ho"


def test_quiet_recordings_are_lifted_and_silence_is_left_alone():
    quiet = aio.Audio(np.full((100, 1), 0.01, dtype=np.float32), 44100)
    assert abs(float(np.max(np.abs(normalize_peak(quiet).samples))) - 0.89) < 1e-4
    silent = aio.Audio(np.zeros((100, 1), dtype=np.float32), 44100)
    assert float(np.max(np.abs(normalize_peak(silent).samples))) == 0.0
