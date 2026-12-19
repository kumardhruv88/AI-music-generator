"""Song recognition (F05): "what's this song?" from a short microphone clip.

Providers, tried in order until one matches:
- the original AutoMixAI recogniser (a Hugging Face Space calling Shazam Core on RapidAPI),
  which the first version of the app used;
- the Shazam Song Recognition API on RapidAPI (free plan: 2,500 requests/month).
The browser's recording (webm/opus, wav, mp3...) is decoded with ffmpeg and re-encoded as a
<= 10 s mono MP3, which keeps the upload small and the answer fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np

from automix.audio.io import decode, encode, resample, to_mono, trim
from automix.errors import AppError

CLIP_S = 10.0


@dataclass
class Match:
    title: str
    artist: str
    album: str | None = None
    release_date: str | None = None
    cover: str | None = None
    apple_music: str | None = None
    shazam_url: str | None = None
    spotify: str | None = None
    offset_s: float | None = None
    provider: str = "shazam"

    def to_response(self) -> dict[str, Any]:
        timecode = None
        if self.offset_s is not None:
            minutes, seconds = divmod(int(self.offset_s), 60)
            timecode = f"{minutes}:{seconds:02d}"
        return {"status": "found", "title": self.title, "artist": self.artist,
                "album": self.album, "release_date": self.release_date, "cover": self.cover,
                "apple_music": self.apple_music, "spotify": self.spotify,
                "shazam_url": self.shazam_url,
                "timecode": timecode, "confidence": None, "provider": self.provider}


class Recognizer(Protocol):
    name: str

    def recognize(self, mp3: bytes) -> Match | None: ...


@dataclass
class RapidShazam:
    api_key: str
    host: str = "shazam-song-recognition-api.p.rapidapi.com"
    timeout_s: float = 45.0
    transport: httpx.BaseTransport | None = None
    name: str = "shazam"

    def recognize(self, mp3: bytes) -> Match | None:
        headers = {"x-rapidapi-key": self.api_key, "x-rapidapi-host": self.host}
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                res = client.post(f"https://{self.host}/recognize/file", headers=headers,
                                  files={"file": ("clip.mp3", mp3, "audio/mpeg")})
        except httpx.HTTPError as exc:
            raise AppError("The recognition service didn't answer. Try again in a moment.",
                           code="PROVIDER_ERROR", status_code=502) from exc
        if res.status_code == 429:
            raise AppError("Song recognition has reached its free monthly limit. "
                           "It resets at the start of next month.",
                           code="QUOTA_EXCEEDED", status_code=503)
        if res.status_code in (401, 403):
            raise AppError("Song recognition is not set up correctly on this server.",
                           code="PROVIDER_NOT_CONFIGURED", status_code=503)
        if res.status_code >= 400:
            raise AppError(f"Recognition failed (HTTP {res.status_code}).",
                           code="PROVIDER_ERROR", status_code=502)
        return parse_shazam(res.json())


@dataclass
class SpaceShazam:
    """The original recogniser: a Hugging Face Space exposing POST /recognize (multipart
    "file") that answers {"status": "found", "title", "artist", "album", "cover", ...}.
    Any failure (Space asleep, quota, timeout) returns None so the next provider is tried."""

    url: str = "https://bharatverse11-song-detection.hf.space"
    timeout_s: float = 60.0
    transport: httpx.BaseTransport | None = None
    name: str = "shazam-core"

    def recognize(self, mp3: bytes) -> Match | None:
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                res = client.post(f"{self.url.rstrip('/')}/recognize",
                                  files={"file": ("clip.mp3", mp3, "audio/mpeg")})
            body = res.json() if res.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(body, dict) or body.get("status") != "found" or not body.get("title"):
            return None
        spotify = body.get("spotify") or None
        if spotify and spotify.startswith("spotify:search:"):
            spotify = "https://open.spotify.com/search/" + spotify.removeprefix("spotify:search:")
        return Match(title=body["title"], artist=body.get("artist") or "Unknown Artist",
                     album=body.get("album"), release_date=body.get("year"),
                     cover=body.get("cover"), apple_music=body.get("apple_music"),
                     shazam_url=body.get("shazam_url"), spotify=spotify, provider=self.name)


def parse_shazam(body: dict[str, Any]) -> Match | None:
    track = body.get("track") or {}
    if not track.get("title"):
        return None
    meta = {}
    for section in track.get("sections") or []:
        if section.get("type") == "SONG":
            meta = {m.get("title"): m.get("text") for m in section.get("metadata") or []}
    hub = track.get("hub") or {}
    apple = spotify = None
    for option in hub.get("options") or []:
        for action in option.get("actions") or []:
            uri = (action.get("uri") or "").split("#", 1)[0]
            if "music.apple.com" in uri and not apple:
                apple = "https://" + uri.split("://", 1)[-1]  # intent:// -> https://
    for provider in hub.get("providers") or []:
        for action in provider.get("actions") or []:
            uri = action.get("uri") or ""
            if uri.startswith("spotify:search:") and not spotify:
                spotify = "https://open.spotify.com/search/" + uri.removeprefix("spotify:search:")
    matches = body.get("matches") or []
    offset = matches[0].get("offset") if matches and isinstance(matches[0], dict) else None
    images = track.get("images") or {}
    return Match(title=track["title"], artist=track.get("subtitle") or "Unknown Artist",
                 album=meta.get("Album"), release_date=meta.get("Released"),
                 cover=images.get("coverarthq") or images.get("coverart"),
                 apple_music=apple, spotify=spotify, shazam_url=track.get("url"),
                 offset_s=float(offset) if offset is not None else None)


def prepare_clip(data: bytes, filename: str | None = None) -> bytes:
    """Any browser recording -> <= 10 s mono 44.1 kHz MP3."""
    ext = (filename or "").rsplit(".", 1)[-1].lower() if filename and "." in filename else None
    audio = decode(data, ext)
    if audio.duration < 2.0:
        raise AppError("That recording is too short. Let it listen for at least 3 seconds.",
                       code="INVALID_PARAMS", status_code=422)
    start = loudest_window(to_mono(audio), CLIP_S)
    clip = resample(to_mono(trim(audio, start, start + CLIP_S)), 44100)
    return encode(normalize_peak(clip), "mp3")


def normalize_peak(audio, target: float = 0.89):
    """Lift a quiet mic recording to about -1 dBFS (never turns silence into noise)."""
    peak = float(np.max(np.abs(audio.samples))) if audio.samples.size else 0.0
    if peak < 1e-4 or peak >= target:
        return audio
    return type(audio)((audio.samples * (target / peak)).astype(np.float32), audio.sr)


def loudest_window(mono, seconds: float, step_s: float = 0.25) -> float:
    """Start (s) of the loudest `seconds` of a recording: skips the silent lead-in before the
    music reaches the mic, and taps or handling noise at the edges."""
    if mono.duration <= seconds:
        return 0.0
    x = mono.samples[:, 0].astype(np.float64)
    hop = max(1, int(step_s * mono.sr))
    energy = np.add.reduceat(x * x, np.arange(0, len(x), hop))
    width = round(seconds / step_s)
    if len(energy) <= width:
        return 0.0
    sums = np.convolve(energy, np.ones(width), mode="valid")
    return float(np.argmax(sums) * hop / mono.sr)


class RecognitionService:
    def __init__(self, recognizers: list[Recognizer]):
        self.recognizers = recognizers

    @property
    def available(self) -> bool:
        return bool(self.recognizers)

    def recognize(self, data: bytes, filename: str | None = None) -> dict[str, Any]:
        if not self.recognizers:
            raise AppError("Song recognition is not configured on this server.",
                           code="PROVIDER_NOT_CONFIGURED", status_code=503)
        mp3 = prepare_clip(data, filename)
        for recognizer in self.recognizers:
            match = recognizer.recognize(mp3)
            if match is not None:
                return match.to_response()
        return {"status": "not_found", "message": "No match found. Try again closer to the "
                                                  "speaker, during the chorus."}
