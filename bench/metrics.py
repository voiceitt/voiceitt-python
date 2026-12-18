"""Turn-taking metrics shared by both harnesses (stdlib only).

A harness run produces, per corpus file, the times (seconds from the start of the file) at which
the framework ended a user turn, the text of each turn, and whether the user was detected as
speaking at all (for non-speech files).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from corpus import Item

CUTOFF_MARGIN = 0.05
"""A turn that ends this close before the true speech end is not counted as a cut-off."""

_SPELLING = {"dr": "doctor", "mr": "mister", "mrs": "missus", "ok": "okay"}


def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation, expand a few abbreviations. Numbers are left as words or
    digits as given, so inverse text normalization differences count as errors."""
    words = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).split()
    return [_SPELLING.get(w, w) for w in words]


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Edit distance in words, and the reference length."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1], len(ref)


@dataclass
class Turn:
    end: float
    """When the framework ended the turn, seconds from the start of the file."""
    text: str


@dataclass
class Run:
    """What a framework did with one corpus file under one configuration."""

    item: str
    config: str
    turns: list[Turn] = field(default_factory=list)
    user_speech_detected: bool = False
    """The framework saw the user start speaking (VAD or STT). On non-speech audio this is what
    would interrupt an agent that is talking."""
    transcripts: list[str] = field(default_factory=list)
    """All final transcripts, in order."""
    error: str = ""


@dataclass
class Score:
    cutoff: bool | None = None
    turns: int = 0
    latency: float | None = None
    errors: int = 0
    words: int = 0
    false_barge_in: bool | None = None
    missed: bool = False


def score(item: Item, run: Run) -> Score:
    s = Score(turns=len(run.turns))
    if not item.is_speech:
        s.false_barge_in = run.user_speech_detected or any(t.text.strip() for t in run.turns)
        return s
    ends = [t.end for t in run.turns]
    s.cutoff = any(t < item.speech_end - CUTOFF_MARGIN for t in ends)
    after = [t for t in ends if t >= item.speech_end - CUTOFF_MARGIN]
    if after:
        s.latency = after[0] - item.speech_end
    else:
        s.missed = True
    text = " ".join(t.text for t in run.turns) or " ".join(run.transcripts)
    s.errors, s.words = word_errors(item.text, text)
    return s


def summarize(rows: list[tuple[Item, Score]]) -> dict[str, Any]:
    speech = [(i, s) for i, s in rows if i.is_speech]
    noise = [(i, s) for i, s in rows if not i.is_speech]
    latencies = sorted(s.latency for _, s in speech if s.latency is not None)
    errors = sum(s.errors for _, s in speech)
    words = sum(s.words for _, s in speech)

    def pct(values: list[float], q: float) -> float | None:
        if not values:
            return None
        return values[min(len(values) - 1, round(q * (len(values) - 1)))]

    return {
        "files": len(speech),
        "cutoff_rate": sum(bool(s.cutoff) for _, s in speech) / len(speech) if speech else None,
        "missed": sum(s.missed for _, s in speech),
        "latency_p50": pct(latencies, 0.5),
        "latency_p90": pct(latencies, 0.9),
        "wer": errors / words if words else None,
        "false_barge_in_rate": (
            sum(bool(s.false_barge_in) for _, s in noise) / len(noise) if noise else None
        ),
    }
