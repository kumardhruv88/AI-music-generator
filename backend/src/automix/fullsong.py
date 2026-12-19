"""Full-length song audio for the AI Cover Studio, so users don't have to find an MP3 (F10).

Provider: JioSaavn's web API (unofficial; large Indian *and* international catalogue, AAC up to
320 kbps). Off by default: enable with AUTOMIX_FULL_SONG_PROVIDER=jiosaavn. It is a testing
convenience, not a licensed source: keep it off for a public or commercial launch.

Flow: the song the user picked in search (iTunes / Deezer metadata) -> search JioSaavn -> score
candidates on title, artist and duration, penalising remixes / covers / karaoke the user didn't
ask for -> short-lived signed stream URL -> download from JioSaavn's CDN only, size-capped.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import httpx

from automix.errors import AppError, ProviderError
from automix.songs import normalise

log = logging.getLogger(__name__)

API = "https://www.jiosaavn.com/api.php"
CDN_HOSTS = ("saavncdn.com",)
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124 Safari/537.36")
BITRATES = ("320", "160")  # best first
MAX_BYTES = 40 << 20  # a 10-minute track at 320 kbps is ~24 MB
MIN_SCORE = 0.62
MIN_TITLE = 0.75
MIN_ARTIST = 0.5  # at least half the credited performers must match

# Versions the user gets only if they asked for them.
VERSION_WORDS = ("remix", "cover", "karaoke", "instrumental", "lofi", "lo-fi", "slowed",
                 "reverb", "sped up", "live", "acoustic", "mashup", "unplugged", "reprise",
                 "8d", "female version", "male version", "dj ", "bootleg", "medley")


class FullSongNotFound(AppError):
    status_code = 404
    code = "FULL_SONG_NOT_FOUND"


@dataclass(frozen=True)
class FullSongMatch:
    id: str
    title: str
    artist: str
    album: str
    duration_s: float | None
    score: float
    has_320: bool
    _media: str  # encrypted media URL, exchanged for a signed stream URL at download time

    def public(self) -> dict:
        return {"provider": "jiosaavn", "id": self.id, "title": self.title,
                "artist": self.artist, "album": self.album, "duration_s": self.duration_s,
                "match_score": round(self.score, 3)}


def cdn_allowed(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        return False
    host = (parsed.host or "").lower()
    return parsed.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in CDN_HOSTS)


def _clean(text) -> str:
    return html.unescape(str(text or "")).strip()


_SPLIT = re.compile(r"\s*(?:,|&|\band\b|\bfeat\.?|\bft\.?|\bx\b|\bwith\b)\s*", re.I)


def artist_names(text: str) -> list[str]:
    """'Pritam, Arijit Singh & Amitabh B.' -> ['pritam', 'arijit singh', 'amitabh b']."""
    return [n for n in (normalise(p) for p in _SPLIT.split(text or "")) if n]


def artist_match(wanted: str, candidate: str) -> float:
    """Share of the wanted artists that appear, as whole names, among the candidate's."""
    want, have = artist_names(wanted), artist_names(candidate)
    if not want:
        return 0.5
    hits = sum(any(SequenceMatcher(None, w, h).ratio() >= 0.85 for h in have) for w in want)
    return hits / len(want)


def _versions(text: str) -> set[str]:
    low = f" {text.lower()} "
    return {w for w in VERSION_WORDS if w in low}


def score(want_title: str, want_artist: str, want_duration: float | None,
          title: str, artists: str, duration: float | None) -> tuple[float, float, float]:
    """(overall, title similarity, artist match) of one candidate, each 0..1."""
    t = SequenceMatcher(None, normalise(want_title), normalise(title)).ratio()
    a = artist_match(want_artist, artists)
    d = 0.5 if not (want_duration and duration) else max(
        0.0, 1.0 - abs(want_duration - duration) / 20.0)
    unwanted = _versions(title) - _versions(want_title)
    return 0.45 * t + 0.30 * a + 0.25 * d - (0.5 if unwanted else 0.0), t, a


class JioSaavnFullSong:
    name = "jiosaavn"

    def __init__(self, transport: httpx.BaseTransport | None = None, timeout_s: float = 20.0,
                 max_bytes: int = MAX_BYTES):
        self.transport, self.timeout_s, self.max_bytes = transport, timeout_s, max_bytes

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout_s, transport=self.transport,
                            headers={"User-Agent": UA, "Referer": "https://www.jiosaavn.com/"})

    def _api(self, client: httpx.Client, call: str, **params) -> dict:
        try:
            r = client.get(API, params={"__call": call, "_format": "json", "_marker": 0,
                                        "api_version": 4, "ctx": "web6dot0", **params})
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError("The full-song service is unavailable right now. Use the 30 s "
                                "quick test or upload the song.") from exc

    def find(self, title: str, artist: str = "", duration_s: float | None = None
             ) -> FullSongMatch:
        title = " ".join(title.split())
        if not title:
            raise FullSongNotFound("Pick a song first.")
        base = re.sub(r"\s*[\(\[].*?[\)\]]", "", title).strip() or title  # "(From ...)" etc.
        lead = re.split(r",|&| feat\.? | ft\.? | x ", artist, maxsplit=1)[0].strip()
        best: FullSongMatch | None = None
        with self._client() as client:
            for query in dict.fromkeys(q for q in (f"{base} {lead}".strip(), base) if q):
                data = self._api(client, "search.getResults", q=query, p=1, n=10)
                for item in data.get("results") or []:
                    info = item.get("more_info") or {}
                    media = info.get("encrypted_media_url")
                    if not media:
                        continue
                    primary = ", ".join(_clean(a.get("name")) for a in
                                        (info.get("artistMap") or {}).get("primary_artists") or [])
                    # primary (performing) artists; composers in "music" don't count
                    names = primary or _clean(item.get("subtitle")).split(" - ")[0]
                    dur = float(info["duration"]) if str(info.get("duration", "")).isdigit() \
                        else None
                    cand_title = _clean(item.get("title"))
                    s, t, a = score(title, artist, duration_s, cand_title, names, dur)
                    # a different performer is a different recording (covers, tribute acts)
                    wrong_artist = bool(artist_names(artist)) and a < MIN_ARTIST
                    if t < MIN_TITLE or wrong_artist or (best is not None and s <= best.score):
                        continue
                    best = FullSongMatch(
                        id=str(item.get("id")), title=cand_title,
                        artist=primary or _clean(item.get("subtitle")),
                        album=_clean(info.get("album")), duration_s=dur, score=s,
                        has_320=str(info.get("320kbps")).lower() == "true", _media=media)
                if best is not None and best.score >= 0.85:
                    break
        if best is None or best.score < MIN_SCORE:
            raise FullSongNotFound(
                "Couldn't find the full version of this song. Use the 30 s quick test or "
                "upload the song file.")
        return best

    def download(self, match: FullSongMatch) -> tuple[bytes, str]:
        """(audio bytes, bitrate) at the best bitrate the CDN serves."""
        rates = BITRATES if match.has_320 else BITRATES[1:]
        with self._client() as client:
            for rate in rates:
                token = self._api(client, "song.generateAuthToken", url=match._media,
                                  bitrate=rate)
                url = token.get("auth_url") or ""
                if not cdn_allowed(url):
                    log.warning("jiosaavn returned a stream outside its CDN: %r", url[:80])
                    continue
                try:
                    data = self._stream(client, url)
                except ProviderError:
                    continue
                if data:
                    return data, rate
        raise ProviderError("Couldn't download the full song right now. Try again, or use the "
                            "30 s quick test.")

    def _stream(self, client: httpx.Client, url: str) -> bytes | None:
        try:
            with client.stream("GET", url) as r:  # no redirects: the CDN URL is final
                if r.status_code != 200:
                    return None
                data = bytearray()
                for chunk in r.iter_bytes():
                    data += chunk
                    if len(data) > self.max_bytes:
                        raise ProviderError("That track is too large to import.")
                return bytes(data) if len(data) > 50_000 else None
        except httpx.HTTPError as exc:
            raise ProviderError("Download interrupted.") from exc

    def fetch(self, title: str, artist: str = "", duration_s: float | None = None
              ) -> tuple[FullSongMatch, bytes, str]:
        match = self.find(title, artist, duration_s)
        data, rate = self.download(match)
        return match, data, rate
