"""Make copies of a recording with a pause of known length inserted between two words.

The pause is filled with the recording's own background noise, taken from its silent start, so
the copies sound like one take. Appends the copies to the folder's manifest.

    python add_pauses.py pavlo A01 --at 3.06 --pauses 1 2 3
"""

from __future__ import annotations

import argparse
import array
from dataclasses import replace

from corpus import AUDIO, load_manifest, read_wav, save_manifest, write_wav


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="folder under audio/, for example pavlo")
    parser.add_argument("item", help="ID of a recording without pauses")
    parser.add_argument("--at", type=float, required=True, help="seconds: a gap between words")
    parser.add_argument("--pauses", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    args = parser.parse_args()
    folder = AUDIO / args.name
    items = load_manifest(folder / "manifest.json")
    source = next(i for i in items if i.id == args.item)
    samples, rate = read_wav(AUDIO.parent / source.path)
    first_speech = source.parts[0][0]
    if not first_speech > 0.3:
        raise SystemExit("need at least 0.3 s of silence at the start to copy the room noise")
    noise = samples[: int((first_speech - 0.1) * rate)]
    cut = int(args.at * rate)
    items = [i for i in items if not i.id.startswith(f"{args.item}-p")]
    for pause in args.pauses:
        filler = array.array("h")
        while len(filler) < int(pause * rate):
            filler.extend(noise)
        filler = filler[: int(pause * rate)]
        out = samples[:cut] + filler + samples[cut:]
        item_id = f"{args.item}-p{pause:g}"
        path = folder / "wav16k" / f"{item_id}.wav"
        write_wav(path, out, rate)
        parts: list[tuple[float, float]] = []
        for start, end in source.parts:
            if start < args.at:
                parts.append((start, min(end, args.at)))
            if end > args.at:
                parts.append((round(max(start, args.at) + pause, 2), round(end + pause, 2)))
        items.append(
            replace(
                source,
                id=item_id,
                path=str(path.relative_to(AUDIO.parent)),
                category=f"pause_{pause:g}s",
                duration=len(out) / rate,
                parts=parts,
            )
        )
        print(f"{item_id}: {len(out) / rate:.1f} s, speech parts {parts}")
    save_manifest(folder / "manifest.json", items)


if __name__ == "__main__":
    main()
