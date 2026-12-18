"""Build a corpus from recordings made with ``RECORDING.md``.

Converts each ``audio/<name>/<ID>.m4a`` (or .wav, .aiff) to 16 kHz mono WAV with macOS
``afconvert``, finds the speech parts by energy, and writes ``audio/<name>/manifest.json`` with
the reference texts from ``corpus.py``. Check the printed speech parts: they are the ground truth
for the cut-off and latency metrics.

    python make_recorded.py pavlo
"""

from __future__ import annotations

import argparse
import subprocess

from corpus import AUDIO, NOISES, PHRASES, Item, find_speech_parts, read_wav, save_manifest

# Texts of the minimal set in RECORDING.md that are not in the synthetic corpus.
EXTRA_TEXT = {
    "E01": ("hesitation", "I want to, um, check my, uh, appointment time."),
}
SUFFIXES = (".m4a", ".wav", ".aiff", ".aif", ".caf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="folder under audio/, for example pavlo")
    parser.add_argument("--min-pause", type=float, default=0.35)
    args = parser.parse_args()
    folder = AUDIO / args.name
    out = folder / "wav16k"
    out.mkdir(exist_ok=True)
    texts = {p.id: (p.category, p.text) for p in PHRASES} | EXTRA_TEXT
    noises = {n for n, _ in NOISES}
    items: list[Item] = []
    for src in sorted(folder.iterdir()):
        if src.suffix.lower() not in SUFFIXES:
            continue
        item_id = src.stem.upper()
        if item_id not in texts and item_id not in noises:
            print(f"skip {src.name}: unknown ID")
            continue
        wav = out / f"{item_id}.wav"
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(src), str(wav)],
            check=True,
        )
        samples, rate = read_wav(wav)
        parts = find_speech_parts(samples, rate, min_pause=args.min_pause)
        # Clicks shorter than 50 ms are not speech.
        parts = [(s, e) for s, e in parts if e - s >= 0.05]
        category, text = texts.get(item_id, ("non_speech", ""))
        items.append(
            Item(
                item_id,
                str(wav.relative_to(AUDIO.parent)),
                category,
                text,
                rate,
                len(samples) / rate,
                parts,
                args.name,
            )
        )
        print(f"{item_id}: {len(samples) / rate:.1f} s, speech parts {parts}")
    save_manifest(folder / "manifest.json", items)
    print(f"{len(items)} files -> {folder / 'manifest.json'}")


if __name__ == "__main__":
    main()
