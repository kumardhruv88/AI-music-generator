import httpx
import pytest

from automix.errors import InvalidParams, ProviderError
from automix.songs import DeezerSearch, ITunesSearch, SongSearchService, normalise

ITUNES = {"resultCount": 2, "results": [
    {"kind": "song", "trackId": 1141609925, "trackName": "Hum Tere Bin Kahin",
     "artistName": "Anuradha Paudwal & Manhar Udhas", "collectionName": "Sadak (OST)",
     "artworkUrl100": "https://is1.example/abc/100x100bb.jpg", "previewUrl": "https://p/1.m4a",
     "trackTimeMillis": 488096, "releaseDate": "1991-12-20T08:00:00Z",
     "trackViewUrl": "https://music.apple.com/x"},
    {"kind": "song", "trackId": 2, "trackName": "Hum Tere Bin Kahin (Remastered)",
     "artistName": "Anuradha Paudwal & Manhar Udhas", "trackTimeMillis": 488000},
]}
DEEZER = {"total": 1, "data": [{"id": 99, "title": "Tum Hi Ho", "duration": 262,
                                "preview": "https://cdn/p.mp3", "artist": {"name": "Arijit Singh"},
                                "album": {"title": "Aashiqui 2", "cover_xl": "https://c/xl.jpg"},
                                "link": "https://deezer.com/track/99"}]}


def transport(routes):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        out = routes[request.url.host]
        return out if isinstance(out, httpx.Response) else httpx.Response(200, json=out)

    t = httpx.MockTransport(handler)
    t.calls = calls
    return t


def service(routes):
    t = transport(routes)
    svc = SongSearchService([ITunesSearch("IN", transport=t), DeezerSearch(transport=t)])
    return svc, t


def test_itunes_results_are_normalised_with_hd_artwork_and_deduped():
    svc, t = service({"itunes.apple.com": ITUNES, "api.deezer.com": DEEZER})
    results = svc.search("hum tere bin")
    assert len(results) == 1  # the "(Remastered)" duplicate is folded
    song = results[0]
    assert song.id == "itunes:1141609925" and song.duration_s == 488.1
    assert song.cover_url.endswith("600x600bb.jpg") and song.release_year == 1991
    assert t.calls[0].url.params["country"] == "IN"


def test_falls_back_to_deezer_when_itunes_is_down():
    svc, _ = service({"itunes.apple.com": httpx.Response(503), "api.deezer.com": DEEZER})
    song = svc.search("tum hi ho")[0]
    assert song.source == "deezer" and song.cover_url == "https://c/xl.jpg"
    assert svc.metrics.snapshot()["search:itunes"]["errors"] == 1


def test_geo_restricted_deezer_counts_as_unavailable_not_empty():
    svc, _ = service({"itunes.apple.com": httpx.Response(500),
                      "api.deezer.com": {"data": [], "total": 218}})
    with pytest.raises(ProviderError) as info:
        svc.search("hum tere bin")
    assert info.value.code == "SEARCH_UNAVAILABLE" and info.value.status_code == 503


def test_genuinely_no_results_is_an_empty_list():
    svc, _ = service({"itunes.apple.com": {"resultCount": 0, "results": []},
                      "api.deezer.com": {"data": [], "total": 0}})
    assert svc.search("zzqx nonexistent song") == []


def test_results_are_cached_by_normalised_query():
    svc, t = service({"itunes.apple.com": ITUNES, "api.deezer.com": DEEZER})
    svc.search("Hum Tere Bin")
    svc.search("  hum   TERE bin ")
    assert len(t.calls) == 1


def test_query_too_short():
    svc, _ = service({"itunes.apple.com": ITUNES, "api.deezer.com": DEEZER})
    with pytest.raises(InvalidParams):
        svc.search(" a ")


def test_normalise_strips_brackets_and_accents():
    assert normalise('Tum Hi Ho (From "Aashiqui 2")') == "tum hi ho"
    assert normalise("Despacito [Remix] – Café") == "despacito cafe"


def test_search_endpoint_validates_before_any_network_call(client):
    res = client.get("/v1/songs/search", params={"q": "x"})
    assert res.status_code == 400 and res.json()["code"] == "INVALID_PARAMS"


# ── preview import ──────────────────────────────────────────────────────────────────────────
from automix.songs import PreviewFetcher, preview_allowed  # noqa: E402

ITUNES_PREVIEW = "https://audio-ssl.itunes.apple.com/itunes-assets/AudioPreview/x/mzaf_1.plus.aac.p.m4a"
DEEZER_PREVIEW = "https://cdns-preview-d.dzcdn.net/stream/c-abc-1.mp3"


@pytest.mark.parametrize("url,ok", [
    (ITUNES_PREVIEW, True),
    (DEEZER_PREVIEW, True),
    ("http://audio-ssl.itunes.apple.com/a.m4a", False),  # https only
    ("https://evil.com/itunes.apple.com.m4a", False),
    ("https://itunes.apple.com.evil.com/a.m4a", False),
    ("https://169.254.169.254/latest/meta-data", False),
    ("https://localhost/a.mp3", False),
    ("not a url", False),
])
def test_preview_host_allowlist(url, ok):
    assert preview_allowed(url) is ok


def _fetcher(handler, **kw):
    return PreviewFetcher(transport=httpx.MockTransport(handler), **kw)


def test_fetch_follows_redirects_only_within_allowed_hosts():
    def ok(request):
        if request.url.host == "audio-ssl.itunes.apple.com":
            return httpx.Response(302, headers={"location": "https://a1.mzstatic.com/p.m4a"})
        return httpx.Response(200, content=b"audio")

    assert _fetcher(ok).fetch(ITUNES_PREVIEW) == b"audio"

    seen = []

    def bad(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"location": "http://10.0.0.1/admin"})

    with pytest.raises(InvalidParams):
        _fetcher(bad).fetch(ITUNES_PREVIEW)
    assert seen == ["audio-ssl.itunes.apple.com"]  # the internal host is never requested


def test_fetch_refuses_disallowed_url_without_a_request():
    def never(request):
        raise AssertionError("no request expected")

    with pytest.raises(InvalidParams):
        _fetcher(never).fetch("https://example.com/a.mp3")


def test_fetch_caps_size_and_reports_upstream_errors():
    with pytest.raises(InvalidParams, match="too large"):
        _fetcher(lambda r: httpx.Response(200, content=b"x" * 100), max_bytes=10).fetch(
            DEEZER_PREVIEW)
    with pytest.raises(ProviderError):
        _fetcher(lambda r: httpx.Response(404)).fetch(DEEZER_PREVIEW)


def test_preview_import_endpoint_adds_clip_to_library(make_client):
    import numpy as np

    from automix.audio import io as aio

    wav = aio.encode(aio.from_array(np.zeros((22050 * 3, 2), np.float32), 22050), "wav")
    client = make_client()
    client.app.state.services.songs.previews = _fetcher(lambda r: httpx.Response(200, content=wav))
    body = {"preview_url": DEEZER_PREVIEW, "title": "Tum Hi Ho", "artist": "Arijit Singh"}
    res = client.post("/v1/songs/preview", json=body, headers={"X-Client-Id": "me"})
    assert res.status_code == 201, res.text
    out = res.json()
    assert out["filename"] == "Arijit Singh - Tum Hi Ho (30s preview).mp3"
    assert out["duration"] == pytest.approx(3, abs=0.1)
    again = client.post("/v1/songs/preview", json=body, headers={"X-Client-Id": "me"}).json()
    assert again["deduplicated"] and again["file_id"] == out["file_id"]

    bad = client.post("/v1/songs/preview", json={"preview_url": "https://example.com/x.mp3"})
    assert bad.status_code == 400
