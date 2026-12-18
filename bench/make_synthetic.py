"""Generate the synthetic corpus with macOS ``say``. Writes ``audio/synthetic/`` and its manifest.

Each phrase part is synthesized on its own, trimmed, and joined with silences of exact length,
so the speech boundaries are known. Two speaking rates: normal and slow (a rough stand-in for
slower speech, not for atypical articulation). Non-speech sounds are generated numerically.
8 kHz copies of the fluent phrases test the telephony path.

    python make_synthetic.py
"""

from __future__ import annotations

import array
import math
import random
import subprocess
import tempfile
from pathlib import Path

from corpus import (
    AUDIO,
    LEAD_SECONDS,
    NOISES,
    PHRASES,
    TAIL_SECONDS,
    Item,
    find_speech_parts,
    read_wav,
    save_manifest,
    write_wav,
)

RATE = 16000
VOICE = "Samantha"
SPEEDS = {"n": 175, "s": 110}
"""Variant suffix to words per minute."""
OUT = AUDIO / "synthetic"


def synthesize(text: str, wpm: int, workdir: Path) -> array.array:
    aiff = workdir / "part.aiff"
    wav = workdir / "part.wav"
    subprocess.run(["say", "-v", VOICE, "-r", str(wpm), "-o", str(aiff), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", str(aiff), str(wav)],
        check=True,
    )
    samples, rate = read_wav(wav)
    assert rate == RATE
    parts = find_speech_parts(samples, rate, min_pause=10.0)
    if not parts:
        raise RuntimeError(f"no speech synthesized for {text!r}")
    start, end = int(parts[0][0] * rate), int(parts[0][1] * rate)
    return samples[start:end]


def silence(seconds: float, rate: int = RATE) -> array.array:
    return array.array("h", bytes(2 * round(seconds * rate)))


def make_phrase(
    phrase_id: str, parts: tuple[str, ...], pauses: tuple[float, ...], wpm: int, workdir: Path
) -> tuple[array.array, list[tuple[float, float]]]:
    audio = silence(LEAD_SECONDS)
    bounds = []
    for i, text in enumerate(parts):
        start = len(audio) / RATE
        audio.extend(synthesize(text, wpm, workdir))
        bounds.append((round(start, 3), round(len(audio) / RATE, 3)))
        if i < len(pauses):
            audio.extend(silence(pauses[i]))
    audio.extend(silence(TAIL_SECONDS))
    return audio, bounds


def downsample_to_8k(samples: array.array) -> array.array:
    """Average pairs of samples: a crude low-pass plus decimation, enough for 8 kHz telephony."""
    return array.array(
        "h", ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2))
    )


def noise_sound(kind: str, rng: random.Random) -> array.array:
    n = round(2.0 * RATE)
    out = [0.0] * n
    if kind == "G01":  # two bursts with a fast attack and decay
        for onset in (0.2, 0.75):
            for i in range(round(0.25 * RATE)):
                env = math.exp(-i / (0.06 * RATE))
                out[round(onset * RATE) + i] += 12000 * env * rng.uniform(-1, 1)
    elif kind == "G02":  # clicks
        for _ in range(16):
            at = rng.randrange(0, n - 200)
            for i in range(80):
                out[at + i] += 9000 * math.exp(-i / 15) * rng.uniform(-1, 1)
    elif kind == "G03":  # low-passed noise, rising and falling
        prev = 0.0
        for i in range(n):
            prev = 0.97 * prev + 0.03 * rng.uniform(-1, 1)
            out[i] = 30000 * prev * math.sin(math.pi * i / n)
    elif kind == "G04":  # decaying low thumps
        for onset in (0.3, 0.8, 1.3):
            for i in range(round(0.15 * RATE)):
                t = i / RATE
                out[round(onset * RATE) + i] += (
                    14000 * math.exp(-t / 0.03) * math.sin(2 * math.pi * 180 * t)
                )
    clipped = (max(-32768, min(32767, round(v))) for v in out)
    return array.array("h", clipped)


def main() -> None:
    items: list[Item] = []
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for phrase in PHRASES:
            for suffix, wpm in SPEEDS.items():
                audio, parts = make_phrase(phrase.id, phrase.parts, phrase.pauses, wpm, workdir)
                item_id = f"{phrase.id}-{suffix}"
                path = OUT / f"{item_id}.wav"
                write_wav(path, audio, RATE)
                items.append(
                    Item(
                        item_id,
                        str(path.relative_to(AUDIO.parent)),
                        phrase.category,
                        phrase.text,
                        RATE,
                        len(audio) / RATE,
                        parts,
                        f"{VOICE}@{wpm}",
                    )
                )
                if phrase.category == "fluent" and suffix == "n":
                    narrow = downsample_to_8k(audio)
                    path8 = OUT / f"{item_id}-8k.wav"
                    write_wav(path8, narrow, 8000)
                    items.append(
                        Item(
                            f"{item_id}-8k",
                            str(path8.relative_to(AUDIO.parent)),
                            "telephony_8k",
                            phrase.text,
                            8000,
                            len(narrow) / 8000,
                            parts,
                            f"{VOICE}@{wpm}",
                        )
                    )
    for noise_id, _ in NOISES:
        audio = silence(2.0)
        audio.extend(noise_sound(noise_id, rng))
        audio.extend(silence(2.0))
        path = OUT / f"{noise_id}.wav"
        write_wav(path, audio, RATE)
        items.append(
            Item(
                noise_id,
                str(path.relative_to(AUDIO.parent)),
                "non_speech",
                "",
                RATE,
                len(audio) / RATE,
                [(2.0, 4.0)],
                "synthetic",
            )
        )
    save_manifest(OUT / "manifest.json", items)
    speech = sum(i.duration for i in items)
    print(f"{len(items)} files, {speech:.0f} s of audio, in {OUT}")


if __name__ == "__main__":
    main()
