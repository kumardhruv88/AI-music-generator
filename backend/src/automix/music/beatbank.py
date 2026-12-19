"""Beat bank: the closest pre-rendered beat when no live GPU is available.

The bank is rendered on Kaggle's free GPU by infra/kaggle/beat_bank (ACE-Step 1.5 turbo, a
genre x mood grid with fitting tempo, key and instruments) and hosted as static files:
`<url>/manifest.json` lists the beats, `<url>/<file>` serves each MP3. It sits last in the
music provider chain, so it only answers when every live generator has failed.

Matching reads the request's caption: genre (with common aliases) counts most, then mood,
tempo, key and shared instrument words. It serves instrumentals only; a request with lyrics
is passed on so the caller can try another route rather than get a beat without the vocals.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from automix.ai.providers import RetryableProviderError
from automix.music.schemas import MusicRequest, MusicResult

ProgressFn = Any

# alias -> bank genre (checked longest first, so "deep house" wins over "house")
GENRE_ALIASES: dict[str, str] = {
    "trap": "trap", "boom bap": "boom bap", "boombap": "boom bap", "hip hop": "boom bap",
    "hip-hop": "boom bap", "rap": "boom bap", "lo-fi": "lo-fi hip hop", "lofi": "lo-fi hip hop",
    "lo fi": "lo-fi hip hop", "drill": "uk drill", "house": "house", "deep house": "house",
    "techno": "techno", "afrobeats": "afrobeats", "afrobeat": "afrobeats", "afro": "afrobeats",
    "amapiano": "afrobeats", "reggaeton": "reggaeton", "dembow": "reggaeton", "r&b": "r&b",
    "rnb": "r&b", "neo-soul": "r&b", "soul": "r&b", "pop": "pop", "synth-pop": "pop",
    "future bass": "future bass", "edm": "future bass", "drum and bass": "drum and bass",
    "drum & bass": "drum and bass", "dnb": "drum and bass", "jungle": "drum and bass",
    "cinematic": "cinematic", "epic": "cinematic", "orchestral": "cinematic",
    "trailer": "cinematic", "rock": "indie rock", "indie": "indie rock", "guitar": "indie rock",
    "bollywood": "bollywood", "hindi": "bollywood", "indian": "bollywood", "desi": "bollywood",
    "dancehall": "dancehall", "phonk": "phonk", "synthwave": "synthwave", "retro": "synthwave",
    "80s": "synthwave", "funk": "funk", "disco": "funk", "jazz": "jazz hop",
    "jazzy": "jazz hop", "chillhop": "jazz hop", "ambient": "ambient", "latin": "latin pop",
}
MOOD_WORDS: dict[str, tuple[str, ...]] = {
    "dark": ("dark", "moody", "sinister", "aggressive", "evil", "menacing", "cold", "gritty"),
    "chill": ("chill", "relaxed", "calm", "cozy", "mellow", "laid back", "laid-back", "smooth",
              "study", "soft", "dreamy"),
    "uplifting": ("upbeat", "happy", "energetic", "uplifting", "feel-good", "sunny", "party",
                  "bright", "summer", "dance", "hype"),
    "emotional": ("sad", "emotional", "melancholic", "melancholy", "heartbreak", "romantic",
                  "nostalgic", "tender", "love"),
}
BPM_RE = re.compile(r"(\d{2,3})\s*bpm", re.I)
WORD_RE = re.compile(r"[a-z0-9&']+")


def _genre(text: str) -> str | None:
    for alias in sorted(GENRE_ALIASES, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", text):
            return GENRE_ALIASES[alias]
    return None


def score(beat: dict[str, Any], text: str, bpm: int | None, key: str | None) -> float:
    """Higher is closer. Genre dominates; tempo and key break ties within a genre."""
    s = 0.0
    genre = _genre(text)
    if genre is not None:
        s += 4.0 if beat["genre"] == genre else 0.0
    for mood, words in MOOD_WORDS.items():  # each mood word in the prompt backs its mood
        if beat["mood"].startswith(mood):
            s += 0.75 * sum(w in text for w in words)
    if bpm:
        s -= min(abs(beat["bpm"] - bpm), 60) / 15.0
    if key and beat["key"].lower() == key.lower():
        s += 0.5
    words = set(WORD_RE.findall(text))
    s += 0.2 * len(words & set(WORD_RE.findall(beat["caption"].lower())))
    return s


@dataclass
class BeatBankProvider:
    url: str
    timeout_s: float = 30.0
    transport: httpx.BaseTransport | None = None
    manifest_ttl_s: float = 3600.0
    max_bytes: int = 10_000_000
    name: str = "beatbank"
    model: str = "acestep-v15-turbo (beat bank)"
    _manifest: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _loaded_at: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout_s, transport=self.transport,
                            follow_redirects=True)

    def beats(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._manifest and time.monotonic() - self._loaded_at < self.manifest_ttl_s:
                return self._manifest
            try:
                with self._client() as client:
                    res = client.get(f"{self.url.rstrip('/')}/manifest.json")
                    res.raise_for_status()
                    beats = res.json().get("beats") or []
            except (httpx.HTTPError, ValueError) as exc:
                if self._manifest:
                    return self._manifest  # keep serving the last good copy
                raise RetryableProviderError(f"{self.name}: manifest unavailable ({exc!s}).") \
                    from exc
            self._manifest = [b for b in beats if b.get("file") and b.get("genre")]
            self._loaded_at = time.monotonic()
            return self._manifest

    def pick(self, req: MusicRequest) -> dict[str, Any]:
        beats = self.beats()
        if not beats:
            raise RetryableProviderError(f"{self.name}: the bank is empty.")
        text = req.caption.lower()
        found = BPM_RE.search(text)
        bpm = req.bpm or (int(found.group(1)) if found else None)
        return max(beats, key=lambda b: score(b, text, bpm, req.key_scale))

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        if not req.instrumental:
            raise RetryableProviderError(f"{self.name}: holds instrumentals only.")
        beat = self.pick(req)
        progress(0.5, "picking the closest beat from the bank")
        try:
            with self._client() as client:
                res = client.get(f"{self.url.rstrip('/')}/{beat['file']}")
                res.raise_for_status()
        except httpx.HTTPError as exc:
            raise RetryableProviderError(f"{self.name}: download failed ({exc!s}).") from exc
        if len(res.content) > self.max_bytes:
            raise RetryableProviderError(f"{self.name}: file too large.")
        ext = beat["file"].rsplit(".", 1)[-1].lower()
        return MusicResult(audio=res.content, ext=ext, provider=self.name, model=self.model,
                           seed=beat.get("seed"), bpm=beat.get("bpm"),
                           key_scale=beat.get("key"), duration=beat.get("duration"),
                           extra={"bank_id": beat.get("id"), "bank_caption": beat.get("caption"),
                                  "closest_match": True})
