"""Benchmark corpus: phrase definitions, the manifest format, and WAV helpers (stdlib only).

Each utterance is a list of speech parts separated by pauses of known length, so the true
speech boundaries are known exactly for synthetic audio. For recorded audio the boundaries are
found by an energy detector (see ``find_speech_parts``).
"""

from __future__ import annotations

import array
import json
import math
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

BENCH = Path(__file__).resolve().parent
AUDIO = BENCH / "audio"
LEAD_SECONDS = 1.0
"""Silence before the first word."""
TAIL_SECONDS = 4.0
"""Silence after the last word. Long enough for the longest silence window plus a final."""


@dataclass(frozen=True)
class Phrase:
    """A phrase spoken as ``parts`` with ``pauses[i]`` seconds of silence after ``parts[i]``."""

    id: str
    category: str
    parts: tuple[str, ...]
    pauses: tuple[float, ...] = ()

    @property
    def text(self) -> str:
        return " ".join(self.parts)


def _p(id: str, category: str, *items: str | float) -> Phrase:
    parts = tuple(i for i in items if isinstance(i, str))
    pauses = tuple(float(i) for i in items if not isinstance(i, str))
    assert len(pauses) == len(parts) - 1, id
    return Phrase(id, category, parts, pauses)


def _words(id: str, category: str, text: str, pause: float) -> Phrase:
    words = text.split()
    return Phrase(id, category, tuple(words), (pause,) * (len(words) - 1))


PHRASES: tuple[Phrase, ...] = (
    _p("A01", "fluent", "What time does the pharmacy close today?"),
    _p("A03", "fluent", "Please remind me to call my doctor tomorrow morning."),
    _p("A05", "fluent", "My order number is four five seven two nine."),
    _p("B01", "pause_1s", "I need to", 1, "reschedule my appointment."),
    _p("B04", "pause_1s", "I want to transfer money", 1, "to my daughter's account."),
    _p("B05", "pause_1s", "The pain started", 1, "three days ago."),
    _p("C01", "pause_2s", "I would like to", 2, "make an appointment."),
    _p("C03", "pause_2s", "I want to pay", 2, "my electricity bill."),
    _p("C04", "pause_2s", "Yesterday I", 2, "fell in the kitchen", 2, "and hurt my wrist."),
    _p("S01", "pause_3s", "My date of birth is", 3, "March fourteenth", 3, "nineteen seventy two."),
    _words("D01", "word_by_word", "I need help with my account.", 0.6),
    _words("D02", "word_by_word", "Please call my wife.", 1.0),
    _p("E02", "hesitation", "Send it to Tuesday, no,", 1, "Wednesday afternoon."),
    _p("F01", "short", "Yes."),
    _p("F02", "short", "No, thank you."),
    _p(
        "H01",
        "dictation",
        "Hi, this is a message for doctor Smith.",
        1,
        "I have been taking the new medication for two weeks",
        2,
        "and I still feel dizzy in the mornings.",
        1,
        "Please call me back when you can.",
    ),
)

NOISES: tuple[tuple[str, str], ...] = (
    ("G01", "two short bursts, like a cough"),
    ("G02", "keyboard clicks"),
    ("G03", "breathing noise"),
    ("G04", "knocks on a table"),
)


@dataclass
class Item:
    """One audio file of the corpus, with its ground truth."""

    id: str
    path: str
    """Relative to ``bench/``."""
    category: str
    text: str
    """Reference transcript. Empty for non-speech."""
    sample_rate: int
    duration: float
    parts: list[tuple[float, float]] = field(default_factory=list)
    """Speech parts as (start, end) seconds."""
    voice: str = ""

    @property
    def speech_start(self) -> float:
        return self.parts[0][0] if self.parts else 0.0

    @property
    def speech_end(self) -> float:
        return self.parts[-1][1] if self.parts else 0.0

    @property
    def is_speech(self) -> bool:
        return bool(self.text)


def item_traces(item: Item) -> Path:
    """Folder of the recorded Voiceitt traces for an item: ``traces/`` next to its manifest."""
    return AUDIO / Path(item.path).relative_to("audio").parts[0] / "traces"


def save_manifest(path: Path, items: list[Item]) -> None:
    path.write_text(json.dumps([asdict(i) for i in items], indent=1) + "\n")


def load_manifest(path: Path) -> list[Item]:
    items = []
    for raw in json.loads(path.read_text()):
        raw["parts"] = [tuple(p) for p in raw["parts"]]
        items.append(Item(**raw))
    return items


def read_wav(path: Path) -> tuple[array.array, int]:
    """Read a mono 16-bit WAV file."""
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need mono 16-bit PCM")
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
        return samples, w.getframerate()


def write_wav(path: Path, samples: array.array, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.tobytes())


def find_speech_parts(
    samples: array.array,
    sample_rate: int,
    *,
    min_pause: float = 0.35,
    threshold_db: float = -40.0,
) -> list[tuple[float, float]]:
    """Find speech parts by frame energy: frames above ``threshold_db`` relative to the loudest
    frame, merged across gaps shorter than ``min_pause`` seconds."""
    frame = sample_rate // 100  # 10 ms
    energies = []
    for start in range(0, len(samples) - frame + 1, frame):
        chunk = samples[start : start + frame]
        energies.append(math.sqrt(sum(s * s for s in chunk) / frame))
    if not energies or max(energies) == 0:
        return []
    floor = max(energies) * 10 ** (threshold_db / 20)
    active = [e > floor for e in energies]
    parts: list[list[float]] = []
    for i, on in enumerate(active):
        if not on:
            continue
        t = i / 100
        if parts and t - parts[-1][1] <= min_pause:
            parts[-1][1] = t + 0.01
        else:
            parts.append([t, t + 0.01])
    return [(round(a, 2), round(b, 2)) for a, b in parts]
