"""Record Voiceitt server events for each corpus file, on the real API.

Streams every file in real time with a given server silence window
(``streaming_vad_min_silence_length``) and saves each server event with the amount of audio sent
when it arrived. The framework harnesses replay these traces through a local fake server, so the
grid of framework settings costs no Voiceitt credits.

Run with the core SDK's environment. Credentials come from an env file (not printed):

    uv run --project .. python record_traces.py audio/synthetic/manifest.json \\
        --env ../../pipecat-voiceitt/.env --silence 0.75 1.25 2.0
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import socketio
from corpus import BENCH, Item, load_manifest, read_wav

from voiceitt import (
    AppCredentials,
    RecognitionOptions,
    RecognitionSession,
    SessionError,
    TokenProvider,
)

RESULT_EVENTS = {
    "start_of_speech",
    "partial_recognition",
    "end_of_speech",
    "recognition",
}
CHUNK_SECONDS = 0.1
EXTRA_SILENCE_SECONDS = 5.0
"""Silence streamed after the file, as a live call keeps streaming. Long enough for the final of
a 3 s window on a recording with little trailing silence. Matches the harnesses."""


class _Recorder:
    def __init__(self) -> None:
        self.sent_seconds = 0.0
        self.t0 = 0.0
        self.events: list[dict[str, Any]] = []


_current: contextvars.ContextVar[_Recorder | None] = contextvars.ContextVar("rec", default=None)
_original_trigger = socketio.AsyncClient._trigger_event


async def _recording_trigger(self: socketio.AsyncClient, event: str, namespace: str, *args: Any):
    recorder = _current.get()
    if recorder is not None and event in RESULT_EVENTS:
        recorder.events.append(
            {
                "after_seconds": round(recorder.sent_seconds, 3),
                "wall": round(time.monotonic() - recorder.t0, 3),
                "event": event,
                "payload": args[0] if args else None,
            }
        )
    return await _original_trigger(self, event, namespace, *args)


socketio.AsyncClient._trigger_event = _recording_trigger  # type: ignore[method-assign]


def load_env(path: Path) -> None:
    """Set VOICEITT_* variables from an env file without echoing them."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("VOICEITT_") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


async def record(item: Item, silence: float, tokens: TokenProvider) -> dict[str, Any]:
    samples, rate = read_wav(BENCH / item.path)
    if rate != 16000:
        # Voiceitt takes 16 kHz. The plugins upsample telephony audio; do the same here.
        with tempfile.TemporaryDirectory() as tmp:
            up = Path(tmp) / "up.wav"
            subprocess.run(
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(BENCH / item.path),
                    str(up),
                ],
                check=True,
            )
            samples, rate = read_wav(up)
    pcm = samples.tobytes()
    step = round(rate * CHUNK_SECONDS) * 2
    recorder = _Recorder()
    _current.set(recorder)
    session = RecognitionSession(
        token_provider=tokens,
        options=RecognitionOptions(streaming_vad_min_silence_length=silence),
    )
    errors: list[str] = []

    async def drain() -> None:
        async for event in session.events():
            if isinstance(event, SessionError):
                errors.append(f"{event.error.root_reason.value}: {event.error.message}")

    await session.start()
    reader = asyncio.create_task(drain())
    recorder.t0 = time.monotonic()
    pcm += bytes(round(rate * EXTRA_SILENCE_SECONDS) * 2)
    for i, offset in enumerate(range(0, len(pcm), step)):
        chunk = pcm[offset : offset + step]
        await session.send_audio(chunk, sample_rate=rate)
        recorder.sent_seconds += len(chunk) / 2 / rate
        # Real-time pacing against the clock, so server latencies are realistic.
        delay = recorder.t0 + (i + 1) * CHUNK_SECONDS - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
    await asyncio.sleep(1.0)
    await session.aclose()
    await asyncio.wait_for(reader, 10)
    return {
        "item": item.id,
        "silence": silence,
        "sent_seconds": round(recorder.sent_seconds, 3),
        "events": recorder.events,
        "errors": errors,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--silence", type=float, nargs="+", default=[0.75])
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--only", nargs="*", help="item IDs to record")
    args = parser.parse_args()
    load_env(args.env)
    items = load_manifest(args.manifest)
    if args.only:
        items = [i for i in items if i.id in args.only]
    out_dir = args.manifest.parent / "traces"
    out_dir.mkdir(exist_ok=True)

    jobs = []
    for item in items:
        # Telephony and non-speech files only at the server default.
        settings = args.silence if item.category not in ("telephony_8k", "non_speech") else [0.75]
        for silence in settings:
            path = out_dir / f"{item.id}@{silence}.json"
            if not path.exists():
                jobs.append((item, silence, path))
    total = sum(i.duration for i, _, _ in jobs)
    print(f"{len(jobs)} recordings, {total / 60:.1f} min of audio")

    tokens = TokenProvider(AppCredentials.from_env())
    gate = asyncio.Semaphore(args.parallel)

    async def run(item: Item, silence: float, path: Path) -> None:
        async with gate:
            try:
                trace = await record(item, silence, tokens)
            except Exception as e:  # noqa: BLE001 -- one failed file must not stop the run
                print(f"{item.id}@{silence}: FAILED {e!r}", flush=True)
                return
            path.write_text(json.dumps(trace, indent=1) + "\n")
            finals = [
                e["payload"].get("text") for e in trace["events"] if e["event"] == "recognition"
            ]
            print(
                f"{item.id}@{silence}: {len(trace['events'])} events, finals={finals}"
                + (f" ERRORS {trace['errors']}" if trace["errors"] else ""),
                flush=True,
            )

    try:
        await asyncio.gather(*(run(*job) for job in jobs))
    finally:
        await tokens.aclose()


if __name__ == "__main__":
    asyncio.run(main())
