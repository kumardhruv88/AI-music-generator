"""Turn raw LLM output into clean, validated lyrics with canonical [Section] headers.

LLMs wrap output in markdown, add preambles ("Sure! Here are..."), emit <think> blocks, and
write headers in many styles (**Chorus:**, ## Verse 1, (Bridge)). Everything downstream
(the LyricsPage and ACE-Step) needs one canonical format, so we normalise here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LYRICS_CHARS = 4000  # ACE-Step accepts up to 4096 characters

_CANONICAL = {
    "intro": "Intro",
    "verse": "Verse",
    "pre-chorus": "Pre-Chorus",
    "prechorus": "Pre-Chorus",
    "pre chorus": "Pre-Chorus",
    "chorus": "Chorus",
    "post-chorus": "Post-Chorus",
    "hook": "Hook",
    "bridge": "Bridge",
    "outro": "Outro",
    "breakdown": "Breakdown",
    "drop": "Drop",
    "interlude": "Interlude",
    "instrumental": "Instrumental",
    "refrain": "Chorus",
}
_NAMES = "|".join(sorted((re.escape(k) for k in _CANONICAL), key=len, reverse=True))
_HEADER = re.compile(
    rf"""^\s*(?:\#{{1,6}}\s*)?[\*_]*\s*[\[\(]?\s*
        (?P<name>{_NAMES})\s*(?P<num>\d+)?
        (?P<mod>\s*[-–:]\s*[^\]\)\*]{{1,40}})?
        \s*[\]\)]?\s*[\*_]*\s*:?\s*[\*_]*\s*$""",
    re.IGNORECASE | re.VERBOSE,
)
_TITLE = re.compile(r"^\s*[\*_#]*\s*title\s*[:\-]\s*(?P<title>.+?)\s*[\*_]*\s*$", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"^\s*```[a-z]*\s*$", re.IGNORECASE)
_CHATTER = re.compile(
    r"^(i hope|hope you|let me know|feel free|enjoy|here (are|is)|sure[,!]|would you like)\b",
    re.IGNORECASE,
)
_LINE_NOISE = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")


class LyricsFormatError(ValueError):
    """Raised when model output can't be turned into usable lyrics."""


@dataclass
class ParsedLyrics:
    title: str
    sections: list[tuple[str, list[str]]]

    def to_text(self) -> str:
        blocks = [f"[{name}]\n" + "\n".join(lines) for name, lines in self.sections]
        return "\n\n".join(blocks)


def _header_name(line: str) -> str | None:
    match = _HEADER.match(line)
    if not match:
        return None
    name = _CANONICAL[match.group("name").lower()]
    if match.group("num"):
        name = f"{name} {int(match.group('num'))}"
    modifier = (match.group("mod") or "").strip(" -–:")
    if modifier and not modifier.isdigit():
        name = f"{name} - {modifier.strip()}"
    return name


def _clean_line(line: str) -> str:
    line = _LINE_NOISE.sub("", line)
    line = line.replace("**", "").replace("__", "").strip()
    if len(line) >= 2 and line[0] == line[-1] and line[0] in "\"'":
        line = line[1:-1].strip()
    return line


def parse_lyrics(raw: str, *, fallback_title: str = "Untitled") -> ParsedLyrics:
    text = _THINK.sub("", raw or "").replace("\r\n", "\n")
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    in_fence = False

    for raw_line in text.split("\n"):
        if _FENCE.match(raw_line):
            if in_fence and sections:
                break  # closing fence: anything after it is assistant chatter
            in_fence = not in_fence
            continue
        if not title and (m := _TITLE.match(raw_line)):
            title = m.group("title").strip().strip("*_\"' ")
            continue
        header = _header_name(raw_line)
        if header:
            current = []
            sections.append((header, current))
            continue
        if current is None:
            continue  # preamble before the first section header
        line = _clean_line(raw_line)
        if line:
            current.append(line)

    if sections:
        last = sections[-1][1]
        while last and _CHATTER.match(last[-1]):
            last.pop()
    sections = [(name, lines) for name, lines in sections if lines]
    _number_unnumbered_verses(sections)
    return ParsedLyrics(title=title or fallback_title, sections=sections)


def _number_unnumbered_verses(sections: list[tuple[str, list[str]]]) -> None:
    if sum(1 for name, _ in sections if name == "Verse") < 2:
        return
    count = 0
    for i, (name, lines) in enumerate(sections):
        if name == "Verse":
            count += 1
            sections[i] = (f"Verse {count}", lines)


def validate(parsed: ParsedLyrics) -> None:
    names = [name.split(" - ")[0] for name, _ in parsed.sections]
    lyric_lines = sum(len(lines) for _, lines in parsed.sections)
    if len(parsed.sections) < 2:
        raise LyricsFormatError("Expected at least two sections.")
    if not any(n.startswith(("Chorus", "Hook")) for n in names):
        raise LyricsFormatError("Lyrics have no [Chorus] or [Hook].")
    if lyric_lines < 8:
        raise LyricsFormatError("Lyrics are too short.")


def fit_length(parsed: ParsedLyrics, max_chars: int = MAX_LYRICS_CHARS) -> ParsedLyrics:
    """Drop trailing sections until the text fits the music model's limit."""
    sections = list(parsed.sections)
    while len(sections) > 2 and len(ParsedLyrics(parsed.title, sections).to_text()) > max_chars:
        sections.pop()
    return ParsedLyrics(parsed.title, sections)
