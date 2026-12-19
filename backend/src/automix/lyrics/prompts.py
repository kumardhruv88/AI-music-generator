"""Prompt templates for the songwriting LLM."""

from __future__ import annotations

from automix.lyrics.schemas import LyricsRequest

STRUCTURES: dict[str, list[str]] = {
    "short": ["Verse 1", "Chorus", "Verse 2", "Chorus"],
    "standard": ["Intro", "Verse 1", "Pre-Chorus", "Chorus", "Verse 2", "Pre-Chorus",
                 "Chorus", "Bridge", "Chorus", "Outro"],
    "long": ["Intro", "Verse 1", "Pre-Chorus", "Chorus", "Verse 2", "Pre-Chorus", "Chorus",
             "Verse 3", "Bridge", "Chorus", "Chorus", "Outro"],
}

SYSTEM_PROMPT = """You are a professional songwriter who writes original, singable lyrics.

Output format (follow exactly, no other text, no markdown, no explanations):
Title: <song title>

[Section Name]
<lyric line>
<lyric line>

Rules:
- Use only these section headers in square brackets: Intro, Verse 1, Verse 2, Verse 3, Pre-Chorus, Chorus, Bridge, Outro.
- The Chorus contains a memorable hook and is repeated with identical or near-identical lines.
- Keep a consistent rhythm: similar syllable counts in matching lines, natural rhymes, concrete imagery.
- Intro and Outro are 1-2 short lines; verses 4-8 lines; choruses 4-6 lines.
- Write fully original lyrics. Never quote or imitate existing songs and never name real artists.
- No hateful, sexual or violent content involving real people or minors."""


def syllable_hint(bpm: int | None) -> str:
    if bpm is None:
        return "Aim for 7-11 syllables per line."
    if bpm < 80:
        return f"Tempo is {bpm} BPM (slow): use 8-12 syllables per line, room for long notes."
    if bpm <= 110:
        return f"Tempo is {bpm} BPM (mid): use 7-10 syllables per line."
    if bpm <= 140:
        return f"Tempo is {bpm} BPM (upbeat): use 6-9 punchy syllables per line."
    return f"Tempo is {bpm} BPM (fast): use short 5-8 syllable lines or rapid rap flow."


def build_user_prompt(req: LyricsRequest) -> str:
    sections = " -> ".join(STRUCTURES[req.structure])
    idea = req.prompt or req.subject or f"a {req.mood} {req.genre} song"
    lines = [
        f"Write a {req.mood} {req.genre} song in {req.language}.",
        f"Song idea: {idea}",
    ]
    if req.subject and req.prompt:
        lines.append(f"Topic to focus on: {req.subject}")
    if req.title:
        lines.append(f"Use this exact title: {req.title}")
    lines += [
        f"Section order: {sections}",
        syllable_hint(req.bpm),
        "Write the section headers exactly as [Intro], [Verse 1], [Chorus], etc.",
    ]
    return "\n".join(lines)
