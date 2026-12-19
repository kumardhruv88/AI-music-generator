"""Song search across worldwide catalogues (F10 search bar).

Keyless public APIs, tried in order with failover:
- iTunes Search API: worldwide storefronts (country=IN, US, GB, ...), 30 s previews, HD artwork.
- Deezer API: large catalogue, but geo-filtered. From some countries (e.g. India) it returns
  `{"data": [], "total": 218}`, so an empty page with a non-zero total counts as *unavailable*,
  not as "no results".
Results are metadata only (title, artist, artwork, preview); the full audio comes from the
user's upload (owner decision, 2026-12-19). PreviewFetcher can also bring a result's ~30 s
preview into the library, so a first cover can be tried before uploading the whole song.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Protocol

import httpx
from pydantic import BaseModel

from automix.ai.metrics import AIMetrics
from automix.errors import InvalidParams, ProviderError

log = logging.getLogger(__name__)


class SongResult(BaseModel):
    id: str  # "<source>:<native id>"
    source: str
    title: str
    artist: str
    album: str | None = None
    cover_url: str | None = None
    duration_s: float | None = None
    preview_url: str | None = None  # ~30 s clip, for confirming the right version
    link: str | None = None
    release_year: int | None = None


class SearchUnavailable(Exception):
    pass


class SongSearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[SongResult]: ...


class _HttpProvider:
    name = "base"

    def __init__(self, timeout_s: float = 8.0, transport: httpx.BaseTransport | None = None):
        self.timeout_s, self.transport = timeout_s, transport

    def _get(self, url: str, params: dict) -> dict:
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                response = client.get(url, params=params, headers={"User-Agent": "AutoMixAI"})
        except httpx.HTTPError as exc:
            raise SearchUnavailable(f"{self.name}: network error") from exc
        if response.status_code != 200:
            raise SearchUnavailable(f"{self.name}: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise SearchUnavailable(f"{self.name}: invalid JSON") from exc


class ITunesSearch(_HttpProvider):
    name = "itunes"
    URL = "https://itunes.apple.com/search"

    def __init__(self, country: str = "IN", **kwargs):
        super().__init__(**kwargs)
        self.country = country

    def search(self, query: str, limit: int) -> list[SongResult]:
        body = self._get(self.URL, {"term": query, "media": "music", "entity": "song",
                                    "limit": limit, "country": self.country})
        results = []
        for item in body.get("results", []):
            if item.get("kind") not in (None, "song") or not item.get("trackId"):
                continue
            artwork = item.get("artworkUrl100")
            results.append(SongResult(
                id=f"itunes:{item['trackId']}", source=self.name,
                title=item.get("trackName", ""), artist=item.get("artistName", ""),
                album=item.get("collectionName"),
                cover_url=artwork.replace("100x100bb", "600x600bb") if artwork else None,
                duration_s=_ms(item.get("trackTimeMillis")),
                preview_url=item.get("previewUrl"), link=item.get("trackViewUrl"),
                release_year=_year(item.get("releaseDate")),
            ))
        return results


class DeezerSearch(_HttpProvider):
    name = "deezer"
    URL = "https://api.deezer.com/search"

    def search(self, query: str, limit: int) -> list[SongResult]:
        body = self._get(self.URL, {"q": query, "limit": limit})
        if "error" in body:
            raise SearchUnavailable(f"{self.name}: {body['error'].get('message', 'error')}")
        data = body.get("data", [])
        if not data and body.get("total", 0) > 0:
            raise SearchUnavailable(f"{self.name}: results withheld (geo-restricted)")
        return [SongResult(
            id=f"deezer:{item['id']}", source=self.name, title=item.get("title", ""),
            artist=(item.get("artist") or {}).get("name", ""),
            album=(item.get("album") or {}).get("title"),
            cover_url=(item.get("album") or {}).get("cover_xl")
            or (item.get("album") or {}).get("cover_medium"),
            duration_s=float(item["duration"]) if item.get("duration") else None,
            preview_url=item.get("preview") or None, link=item.get("link"),
        ) for item in data if item.get("id")]


# Preview CDNs of the catalogues we search. Anything else is refused, so this endpoint can't be
# used to make the server fetch arbitrary (or internal) URLs.
PREVIEW_HOSTS = ("itunes.apple.com", "mzstatic.com", "dzcdn.net", "deezer.com")
MAX_PREVIEW_BYTES = 5 << 20  # a 30 s AAC/MP3 preview is ~0.5-1 MB


def preview_allowed(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        return False
    host = (parsed.host or "").lower()
    return parsed.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in PREVIEW_HOSTS)


class PreviewFetcher:
    """Downloads a search result's preview clip, following redirects only within PREVIEW_HOSTS."""

    def __init__(self, timeout_s: float = 15.0, transport: httpx.BaseTransport | None = None,
                 max_bytes: int = MAX_PREVIEW_BYTES):
        self.timeout_s, self.transport, self.max_bytes = timeout_s, transport, max_bytes

    def fetch(self, url: str) -> bytes:
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
            for _ in range(4):
                if not preview_allowed(url):
                    raise InvalidParams("Previews can only be imported from iTunes or Deezer.")
                try:
                    with client.stream("GET", url, headers={"User-Agent": "AutoMixAI"}) as r:
                        if r.is_redirect and "location" in r.headers:
                            url = str(r.url.join(r.headers["location"]))
                            continue
                        if r.status_code != 200:
                            raise ProviderError(
                                f"The preview is unavailable (HTTP {r.status_code}).")
                        data = bytearray()
                        for chunk in r.iter_bytes():
                            data += chunk
                            if len(data) > self.max_bytes:
                                raise InvalidParams("That preview is too large to import.")
                        return bytes(data)
                except httpx.HTTPError as exc:
                    raise ProviderError("Could not download the preview. Try again.") from exc
        raise ProviderError("The preview redirected too many times.")


class SongSearchService:
    def __init__(self, providers: list[SongSearchProvider], metrics: AIMetrics | None = None,
                 ttl_s: float = 3600, cache_size: int = 512,
                 previews: PreviewFetcher | None = None, full_song=None):
        self.providers = providers
        self.previews = previews or PreviewFetcher()
        self.full_song = full_song  # automix.fullsong provider, or None when disabled
        self.metrics = metrics or AIMetrics()
        self.ttl_s, self.cache_size = ttl_s, cache_size
        self._cache: OrderedDict[str, tuple[float, list[SongResult]]] = OrderedDict()
        self._lock = threading.Lock()

    def search(self, query: str, limit: int = 10) -> list[SongResult]:
        query = " ".join(query.split())[:100]
        if len(query) < 2:
            raise InvalidParams("Type at least 2 characters to search.")
        limit = max(1, min(limit, 25))
        key = f"{normalise(query)}|{limit}"
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.monotonic() - hit[0] < self.ttl_s:
                self._cache.move_to_end(key)
                return hit[1]

        failures = []
        for provider in self.providers:
            started = time.perf_counter()
            try:
                results = provider.search(query, limit)
            except SearchUnavailable as exc:
                self.metrics.record(f"search:{provider.name}", latency_ms=_since(started), ok=False)
                failures.append(str(exc))
                continue
            self.metrics.record(f"search:{provider.name}", latency_ms=_since(started), ok=True)
            if results:
                results = _dedupe(results)[:limit]
                with self._lock:
                    self._cache[key] = (time.monotonic(), results)
                    if len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                return results
        if failures and len(failures) == len(self.providers):
            raise ProviderError("Song search is unavailable right now: " + "; ".join(failures),
                                code="SEARCH_UNAVAILABLE", status_code=503)
        return []


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text)  # "(From 'Sadak')", "[Remastered]"
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text).split())


def _dedupe(results: list[SongResult]) -> list[SongResult]:
    seen, out = set(), []
    for r in results:
        key = (normalise(r.title), normalise(r.artist))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _ms(value) -> float | None:
    return round(value / 1000, 1) if isinstance(value, int | float) and value > 0 else None


def _year(value: str | None) -> int | None:
    return int(value[:4]) if value and value[:4].isdigit() else None


def _since(started: float) -> float:
    return (time.perf_counter() - started) * 1000
