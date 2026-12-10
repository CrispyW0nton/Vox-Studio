"""Sentence-level layering: render every sentence with its own delivery, then assemble them on a timeline.

Long multi-sentence generations flatten intent changes, turn questions into statements and drift "far away"
(measured -6 to -8 dB and a 0.71-0.78 spectral-centroid ratio from start to end). So a line is split into
sentences, each sentence gets the recipe label that fits it, and the takes are layered back together with
natural gaps over the takes' own room tone.

Rules (from director listening sessions):
  * split at sentence ends (. ? ! ...) followed by a capital or a quote;
  * a one-word non-question sentence ("Good.", "Right.") rides with its neighbour;
  * written non-verbal beats ("Bah.", "Heh.") are never synthesised: the character's real sound is spliced;
  * every sentence ending in '?' gets the 'question' label (render it from clips that end on a rising pitch),
    unless the line is a knowing tag question - label by intent, not by the '?';
  * gap before a sentence follows the previous ending (? 0.35 s, ! 0.30, ... 0.55, . 0.45); an inline stage
    direction sets the gap after it (sigh 0.9, pause 1.0, laugh 0.7, other 0.6).
Some characters sound "too variant" when phrases are split (check per character): set split=False for them and
render the whole line conditioned on the character's typical clips instead.
"""
from __future__ import annotations

import re

END_GAP = {"?": 0.35, "!": 0.30, "...": 0.55, ".": 0.45}
SPLICE_TOKENS = ("bah", "heh", "hah", "hmph", "hmm", "hm", "huh", "ugh", "tsk", "pah")
WORD = re.compile(r"[A-Za-z']+")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.casefold())


def is_splice(sentence: str) -> str | None:
    words = WORD.findall(sentence)
    if len(words) == 1 and words[0].casefold() in SPLICE_TOKENS and not sentence.rstrip().endswith("?"):
        return words[0].casefold()
    return None


def sentences(text: str) -> list[str]:
    parts, start = [], 0
    for m in re.finditer(r"(?:\.\.\.|…|[.!?])[\"”]?\s+(?=[\"“A-Z])", text):
        parts.append(text[start:m.end()].strip())
        start = m.end()
    parts.append(text[start:].strip())
    out: list[str] = []
    for s in (p for p in parts if p):
        one_word = len(WORD.findall(s)) == 1 and not s.endswith("?")
        if one_word and not is_splice(s) and out and not out[-1].endswith("?") and not is_splice(out[-1]):
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    merged, carry = [], ""
    for s in out:  # a leading one-word sentence joins the next
        if carry:
            s, carry = f"{carry} {s}", ""
        if len(WORD.findall(s)) == 1 and not s.endswith("?") and not is_splice(s):
            carry = s
            continue
        merged.append(s)
    if carry:
        merged.append(carry)
    return merged


def cue_gaps(display: str) -> dict[str, float]:
    """Normalised start of the sentence after each inline stage direction -> gap seconds."""
    gaps = {}
    for m in re.finditer(r"\*?\(([^)]*)\)\*?|\*([^*]+)\*", display):
        if not display[:m.start()].strip():
            continue  # a leading direction adds no gap
        cue = (m.group(1) or m.group(2) or "").casefold()
        after = norm(display[m.end():])[:30]
        gaps[after] = 0.9 if "sigh" in cue else 1.0 if "pause" in cue else 0.7 if "laugh" in cue else 0.6
    return gaps


def strip_directions(text: str) -> str:
    return re.sub(r"\s{2,}", " ", re.sub(r"\*?\([^)]*\)\*?|\*[^*]+\*", " ", text)).strip()


def plan_line(line_id: str, display_text: str, label_for=None, split: bool = True) -> dict:
    """Return a layering plan for one line.

    label_for(sentence) -> recipe label; defaults to 'natural'. Questions always get 'question'.
    Plan rows: {id, text, delivery, gap_before, splice_before, splice_after}. The joined spoken text must
    rebuild the original words exactly (checked).
    """
    label_for = label_for or (lambda s: "natural")
    spoken = strip_directions(display_text)
    parts = sentences(spoken) if split else [spoken]
    gaps_by_cue = cue_gaps(display_text)
    rows, prev = [], None
    for s in parts:
        token = is_splice(s)
        if token:
            if rows:
                rows[-1]["splice_after"] = token
            else:
                rows.append({"pending_splice_before": token})
            prev = "."
            continue
        stripped = s.rstrip('"”')
        label = "question" if stripped.endswith("?") else label_for(s)
        gap = 0.0 if prev is None else END_GAP["..." if prev == "..." else prev]
        gap = next((g for k, g in gaps_by_cue.items() if k and norm(s).startswith(k[:min(len(k), 20)])), gap)
        row = {"id": f"{line_id}-{len([r for r in rows if 'id' in r]) + 1:02d}", "text": s.replace('"', "")
               .replace("“", "").replace("”", ""), "delivery": label, "gap_before": gap,
               "splice_before": None, "splice_after": None}
        if rows and "pending_splice_before" in rows[-1]:
            row["splice_before"] = rows.pop()["pending_splice_before"]
        rows.append(row)
        prev = "..." if stripped.endswith(("...", "…")) else stripped[-1] if stripped[-1] in "?!." else "."
    if rows and rows[0].get("id"):
        rows[0]["gap_before"] = 0.0
    if norm(" ".join(parts)) != norm(spoken):
        raise ValueError(f"{line_id}: sentences do not rebuild the spoken text")
    return {"id": line_id, "display_text": display_text, "spoken": spoken, "sentences": rows}
