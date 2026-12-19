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
