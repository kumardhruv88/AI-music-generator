import pytest

from automix.lyrics.formatting import LyricsFormatError, fit_length, parse_lyrics, validate

MESSY = """<think>The user wants a sad song...</think>
Sure! Here are your lyrics:

```
**Title:** "Neon Rain"

**[Intro]**
Mm, city lights

## Verse 1
1. Walking down the empty street
2. Echoes of your fading heartbeat
- Every window tells a lie
- Every taxi passes by

(Chorus)
"Neon rain, wash me away"
Neon rain, I can't stay
Neon rain, wash me away
Into the gray

Verse:
Second verse line one
Second verse line two

Bridge - whispered:
Hold on, hold on

**Outro:**
Fade out
```
Hope you like it!"""


def test_parses_messy_llm_output_into_canonical_sections():
    parsed = parse_lyrics(MESSY)
    names = [name for name, _ in parsed.sections]
    assert parsed.title == "Neon Rain"
    assert names == ["Intro", "Verse 1", "Chorus", "Verse", "Bridge - whispered", "Outro"]
    verse1 = parsed.sections[1][1]
    assert verse1[0] == "Walking down the empty street"  # numbering removed
    assert verse1[2] == "Every window tells a lie"  # bullet removed
    assert parsed.sections[2][1][0] == "Neon rain, wash me away"  # quotes removed
    assert "Hope you like it" not in parsed.to_text()
    assert "<think>" not in parsed.to_text()


def test_to_text_uses_bracket_headers():
    text = parse_lyrics(MESSY).to_text()
    assert text.startswith("[Intro]\nMm, city lights\n\n[Verse 1]\n")


def test_unnumbered_verses_get_numbers_when_repeated():
    parsed = parse_lyrics("[Verse]\na\nb\n[Chorus]\nc\nd\n[Verse]\ne\nf\n")
    assert [n for n, _ in parsed.sections] == ["Verse 1", "Chorus", "Verse 2"]


def test_validate_requires_chorus():
    parsed = parse_lyrics("[Verse 1]\n" + "line\n" * 6 + "[Verse 2]\n" + "line\n" * 6)
    with pytest.raises(LyricsFormatError, match="Chorus"):
        validate(parsed)


def test_validate_rejects_too_short():
    with pytest.raises(LyricsFormatError):
        validate(parse_lyrics("[Verse 1]\na\n[Chorus]\nb\n"))


def test_validate_accepts_good_lyrics():
    validate(parse_lyrics(MESSY))


def test_fit_length_drops_trailing_sections():
    raw = "".join(f"[Verse {i}]\n" + ("word " * 40 + "\n") * 4 for i in range(1, 12))
    fitted = fit_length(parse_lyrics(raw), max_chars=2000)
    assert len(fitted.to_text()) <= 2000
    assert fitted.sections[0][0] == "Verse 1"


def test_lyric_line_mentioning_chorus_is_not_a_header():
    parsed = parse_lyrics("[Verse 1]\nThe chorus of the birds at dawn\nline two\n")
    assert len(parsed.sections) == 1
    assert parsed.sections[0][1][0] == "The chorus of the birds at dawn"


def test_trailing_chatter_without_fence_is_dropped():
    parsed = parse_lyrics("[Chorus]\nla la\nla la\nI hope you enjoy these lyrics!\n")
    assert parsed.sections[0][1] == ["la la", "la la"]
