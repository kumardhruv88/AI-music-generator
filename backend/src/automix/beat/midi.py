"""A minimal Standard MIDI File (format 1) writer for the voice-to-beat arrangement."""

from __future__ import annotations

import struct

from automix.beat.arrange import Arrangement, Event

PPQ = 480
TICKS_PER_STEP = PPQ // 4
DRUM_NOTES = {"kick": 36, "snare": 38, "clap": 39, "hat": 42, "open_hat": 46}
PROGRAMS = {"synth": 38, "piano": 0, "ambient": 89, "drums": 0}  # GM: synth bass 1, piano, pad


def _vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _track(events: list[tuple[int, bytes]], name: str) -> bytes:
    body = b"\x00\xff\x03" + _vlq(len(name)) + name.encode()
    now = 0
    for tick, data in sorted(events, key=lambda e: (e[0], e[1][0] & 0xF0 == 0x90)):
        body += _vlq(tick - now) + data
        now = tick
    body += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + body


def _notes(events: list[Event], channel: int, program: int, name: str) -> bytes:
    out: list[tuple[int, bytes]] = [(0, bytes([0xC0 | channel, program]))]
    for e in events:
        on = round(e.step * TICKS_PER_STEP)
        off = on + max(1, round(e.steps * TICKS_PER_STEP) - 1)
        out.append((on, bytes([0x90 | channel, e.midi & 0x7F, e.velocity & 0x7F])))
        out.append((off, bytes([0x80 | channel, e.midi & 0x7F, 0])))
    return _track(out, name)


def to_midi(arr: Arrangement) -> bytes:
    tempo = round(60_000_000 / arr.bpm)
    meta = _track([(0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
                   (0, b"\xff\x58\x04\x04\x02\x18\x08")], "AutoMix voice-to-beat")
    tracks = [meta]
    if arr.lead:
        tracks.append(_notes(arr.lead, 0, PROGRAMS[arr.instrument], "Your idea"))
    if arr.chords:
        tracks.append(_notes(arr.chords, 1, 89, "Chords"))
    if arr.bass:
        tracks.append(_notes(arr.bass, 2, 38, "Bass"))
    if arr.drums:
        hits = [Event(step, 0.5, DRUM_NOTES[kind], v) for step, kind, v in arr.drums]
        tracks.append(_notes(hits, 9, 0, "Drums"))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQ)
    return header + b"".join(tracks)
