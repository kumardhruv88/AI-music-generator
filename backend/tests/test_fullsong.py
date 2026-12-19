import httpx
import numpy as np
import pytest

from automix.audio import io as aio
from automix.errors import ProviderError
from automix.fullsong import (
    FullSongNotFound,
    JioSaavnFullSong,
    artist_match,
    cdn_allowed,
    score,
)


def item(id_, title, artists, duration, media="enc", kbps320=True):
    return {"id": id_, "title": title, "subtitle": f"{artists} - Album",
            "more_info": {"duration": str(duration), "encrypted_media_url": f"{media}-{id_}",
                          "320kbps": "true" if kbps320 else "false", "album": "Album",
                          "artistMap": {"primary_artists": [
                              {"name": n.strip()} for n in artists.split(",")]}}}


CANDIDATES = [
    item("remix", "Rolling In The Deep (DJ Unofficial Remix)", "DJ Someone", 283),
    item("cover", "Rolling In The Deep", "Hello I&#039;m Adele", 229),
    item("orig", "Rolling In The Deep", "Adele", 228),
]
AUDIO = b"\x00" * 120_000


class Fake:
    """JioSaavn API + CDN. cdn: bitrate -> (status, host)."""

    def __init__(self, results=CANDIDATES, cdn=None):
        self.results, self.requests = results, []
        self.cdn = cdn or {"320": (200, "aac.saavncdn.com"), "160": (200, "aac.saavncdn.com")}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "www.jiosaavn.com":
            call = request.url.params["__call"]
            if call == "search.getResults":
                return httpx.Response(200, json={"results": self.results})
            rate = request.url.params["bitrate"]
            _, host = self.cdn[rate]
            return httpx.Response(200, json={"auth_url": f"https://{host}/x_{rate}.mp4?sig=1"})
        assert request.headers["referer"] == "https://www.jiosaavn.com/"
        rate = request.url.path.rsplit("_", 1)[1].split(".")[0]
        status, _ = self.cdn[rate]
        return httpx.Response(status, content=AUDIO if status == 200 else b"")


def provider(fake, **kw):
    return JioSaavnFullSong(transport=httpx.MockTransport(fake), **kw)


def test_picks_the_original_over_remixes_and_tribute_acts():
    m = provider(Fake()).find("Rolling in the Deep", "Adele", 228)
    assert m.id == "orig" and m.artist == "Adele" and m.score > 0.95


def test_wrong_performer_is_not_found_rather_than_a_cover():
    fake = Fake(results=[item("cover", "Someone Like You", "Hello I'm Adele", 286)])
    with pytest.raises(FullSongNotFound):
        provider(fake).find("Someone Like You", "Adele", 285)


def test_remix_is_kept_when_the_user_asked_for_it():
    s_orig, *_ = score("Song (Remix)", "A", 200, "Song", "A", 200)
    s_remix, *_ = score("Song (Remix)", "A", 200, "Song (Remix)", "A", 200)
    assert s_remix > s_orig - 0.01
    plain, *_ = score("Song", "A", 200, "Song (Club Remix)", "A", 200)
    assert plain < 0.62


def test_artist_names_match_whole_names():
    assert artist_match("Mithoon & Arijit Singh", "Mithoon, Arijit Singh") == 1
    assert artist_match("Luis Fonsi feat. Daddy Yankee", "Luis Fonsi") == 0.5
    assert artist_match("Adele", "Hello I'm Adele") == 0


def test_downloads_320_and_falls_back_to_160():
    fake = Fake()
    m = provider(fake).find("Rolling in the Deep", "Adele", 228)
    data, rate = provider(fake).download(m)
    assert data == AUDIO and rate == "320"

    fake = Fake(cdn={"320": (403, "aac.saavncdn.com"), "160": (200, "aac.saavncdn.com")})
    assert provider(fake).download(m) == (AUDIO, "160")


def test_stream_outside_the_cdn_is_never_requested():
    fake = Fake(cdn={"320": (200, "evil.example"), "160": (200, "169.254.169.254")})
    m = provider(fake).find("Rolling in the Deep", "Adele", 228)
    with pytest.raises(ProviderError):
        provider(fake).download(m)
    assert {r.url.host for r in fake.requests} == {"www.jiosaavn.com"}
    assert cdn_allowed("https://aac.saavncdn.com/a.mp4")
    assert not cdn_allowed("http://aac.saavncdn.com/a.mp4")
    assert not cdn_allowed("https://saavncdn.com.evil.io/a.mp4")


def test_size_cap_and_service_outage():
    m = provider(Fake()).find("Rolling in the Deep", "Adele", 228)
    with pytest.raises(ProviderError):
        provider(Fake(), max_bytes=1000).download(m)

    def down(request):
        raise httpx.ConnectError("offline")

    with pytest.raises(ProviderError, match="unavailable"):
        provider(down).find("Anything", "Anyone")


def test_full_song_endpoint(make_client):
    client = make_client()
    body = {"title": "Rolling in the Deep", "artist": "Adele", "duration_s": 228}
    off = client.post("/v1/songs/full", json=body)
    assert off.status_code == 404 and off.json()["code"] == "FULL_SONG_DISABLED"

    wav = aio.encode(aio.from_array(np.zeros((22050 * 4, 2), np.float32), 22050), "wav")
    fake = Fake()
    global AUDIO
    AUDIO, saved = wav, AUDIO
    try:
        client.app.state.services.songs.full_song = provider(fake)
        res = client.post("/v1/songs/full", json=body, headers={"X-Client-Id": "me"})
    finally:
        AUDIO = saved
    assert res.status_code == 201, res.text
    out = res.json()
    assert out["filename"].startswith("Adele - Rolling In The Deep")
    assert out["bitrate_kbps"] == 320 and out["source"]["id"] == "orig"
    assert out["duration"] == pytest.approx(4, abs=0.1)
    assert client.get("/health").json()["capabilities"]["full_song"] is True
