"""Turn harness results into Markdown tables.

python report.py audio/synthetic/manifest.json > results/synthetic.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from corpus import BENCH, Item, load_manifest
from metrics import Run, Score, Turn, score, summarize

GROUPS = {
    "fluent": "no pause",
    "telephony_8k": "8 kHz, no pause",
    "short": "short answer",
    "pause_1s": "1 s pause",
    "hesitation": "1 s pause + hesitation",
    "word_by_word": "word by word",
    "pause_2s": "2 s pauses",
    "pause_3s": "3 s pauses",
    "dictation": "dictation, 1-2 s pauses",
}


def load_runs(path: Path) -> list[Run]:
    runs = []
    for line in path.read_text().splitlines():
        raw = json.loads(line)
        raw["turns"] = [Turn(**t) for t in raw["turns"]]
        runs.append(Run(**raw))
    return runs


def fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.0f}%" if pct else f"{value:.2f}"


def table(framework: str, items: dict[str, Item], runs: list[Run]) -> str:
    by_config: dict[str, list[tuple[Item, Score]]] = defaultdict(list)
    failed: dict[str, int] = defaultdict(int)
    for run in runs:
        if run.error:
            failed[run.config] += 1
            continue
        item = items[run.item]
        by_config[run.config].append((item, score(item, run)))
    lines = [
        f"### {framework}",
        "",
        "| Config | Files | Cut-off rate | Missed turns | Latency p50 (s) | Latency p90 (s) "
        "| WER | False barge-in |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for config, rows in by_config.items():
        s = summarize(rows)
        lines.append(
            f"| `{config}` | {s['files']} | {fmt(s['cutoff_rate'], True)} | {s['missed']} | "
            f"{fmt(s['latency_p50'])} | {fmt(s['latency_p90'])} | {fmt(s['wer'], True)} | "
            f"{fmt(s['false_barge_in_rate'], True)} |"
        )
    if failed:
        lines.append("")
        lines.append("Failed runs (excluded): " + ", ".join(f"{c}: {n}" for c, n in failed.items()))
    lines += ["", f"Cut-off rate by pause pattern ({framework}):", ""]
    configs = list(by_config)
    lines.append("| Pause pattern | " + " | ".join(f"`{c}`" for c in configs) + " |")
    lines.append("|---|" + "---|" * len(configs))
    for group, label in GROUPS.items():
        cells = []
        for config in configs:
            rows = [(i, s) for i, s in by_config[config] if i.category == group]
            if not rows:
                cells.append("-")
                continue
            cut = sum(bool(s.cutoff) for _, s in rows)
            cells.append(f"{cut}/{len(rows)}")
        if any(c != "-" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    items = {i.id: i for i in load_manifest(args.manifest)}
    name = args.manifest.parent.name
    print(voiceitt_table(args.manifest))
    for framework in ("livekit", "pipecat"):
        path = BENCH / "results" / f"{framework}-{name}.jsonl"
        if path.exists():
            print(
                table(
                    {"livekit": "LiveKit Agents", "pipecat": "Pipecat"}[framework],
                    items,
                    load_runs(path),
                )
            )


def voiceitt_table(manifest: Path) -> str:
    """Server-side view from the recorded traces: segments per utterance, final latency, WER."""
    from collections import defaultdict as _dd

    from metrics import word_errors

    items = {i.id: i for i in load_manifest(manifest)}
    stats: dict[tuple[str, float], list[tuple[Item, dict]]] = _dd(list)
    for path in sorted((manifest.parent / "traces").glob("*.json")):
        trace = json.loads(path.read_text())
        item = items.get(trace["item"])
        if item is None or not item.is_speech:
            continue
        key = ("8 kHz" if item.category == "telephony_8k" else "16 kHz", trace["silence"])
        stats[key].append((item, trace))
    lines = [
        "### Voiceitt server (from the traces)",
        "",
        "| Audio | Server silence (s) | Files | Utterances split | Final after speech end, "
        "p50 / p90 (s) | WER |",
        "|---|---|---|---|---|---|",
    ]
    for (audio, silence), rows in sorted(stats.items()):
        split = 0
        delays = []
        errors = words = 0
        for item, trace in rows:
            finals = [e for e in trace["events"] if e["event"] == "recognition"]
            texts = [e["payload"].get("text") or "" for e in finals]
            if len([t for t in texts if t.strip()]) > 1:
                split += 1
            if finals:
                delays.append(finals[-1]["after_seconds"] - item.speech_end)
            e, w = word_errors(item.text, " ".join(texts))
            errors, words = errors + e, words + w
        delays.sort()
        p50 = delays[len(delays) // 2] if delays else None
        p90 = delays[min(len(delays) - 1, round(0.9 * (len(delays) - 1)))] if delays else None
        lines.append(
            f"| {audio} | {silence} | {len(rows)} | {split}/{len(rows)} | "
            f"{fmt(p50)} / {fmt(p90)} | {fmt(errors / words if words else None, True)} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
