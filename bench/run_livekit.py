"""Replay the corpus through a LiveKit AgentSession and measure its turn-taking.

Audio goes in real time through a real AgentSession with the real Voiceitt plugin and Silero
VAD. Voiceitt itself is replaced by a local fake server that replays the events recorded from
the real API (``record_traces.py``) at the same points in the audio. No LLM or TTS: the agent
never answers. Turn ends are taken from ``on_user_turn_completed``.

    ../../livekit-plugins-voiceitt/.venv/bin/python run_livekit.py audio/synthetic/manifest.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from corpus import BENCH, Item, item_traces, load_manifest, read_wav

# The local turn detector, not the LiveKit Cloud one.
for _var in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_URL", "LIVEKIT_INFERENCE_URL"):
    os.environ.pop(_var, None)

from livekit import rtc  # noqa: E402
from livekit.agents import (  # noqa: E402
    Agent,
    AgentSession,
    StopResponse,
    TurnHandlingOptions,
    inference,
    llm,
    utils,
)
from livekit.agents.voice.io import AudioInput  # noqa: E402
from livekit.plugins import silero, voiceitt  # noqa: E402
from metrics import Run, Turn  # noqa: E402

from voiceitt import ReconnectPolicy, SessionConfig  # noqa: E402
from voiceitt.testing import FakeVoiceittServer, ScriptStep  # noqa: E402

FRAME_SECONDS = 0.02
SETTLE_SECONDS = 5.0
"""Silence sent after the file, as a live call keeps streaming."""


@dataclass(frozen=True)
class Config:
    name: str
    silence: float
    """Voiceitt ``streaming_vad_min_silence_length`` (selects the recorded trace)."""
    turn_detection: str
    """``stt``, ``vad`` or ``model`` (LiveKit's local turn detector)."""
    endpointing: dict[str, Any] = field(default_factory=dict)
    vad_min_silence: float = 0.55
    """Silero ``min_silence_duration`` (plugin default 0.55)."""


CONFIGS = [
    Config("stt/0.75", 0.75, "stt"),
    Config("stt/1.25", 1.25, "stt"),
    Config("stt/2.0", 2.0, "stt"),
    Config("stt/0.75+min2.0", 0.75, "stt", {"min_delay": 2.0}),
    Config("vad/min0.5", 0.75, "vad"),
    Config("vad/min1.5", 0.75, "vad", {"min_delay": 1.5}),
    Config("vad/min2.5", 0.75, "vad", {"min_delay": 2.5}),
    Config("vad/dynamic", 0.75, "vad", {"mode": "dynamic"}),
    Config("model/default", 0.75, "model"),
    Config("model/min1.0-max4.0", 0.75, "model", {"min_delay": 1.0, "max_delay": 4.0}),
    Config("stt/3.0", 3.0, "stt"),
    Config("vad/min3.5", 0.75, "vad", {"min_delay": 3.5}),
]


class _AudioInput(AudioInput):
    def __init__(self) -> None:
        super().__init__(label="bench")
        self.frames = utils.aio.Chan[rtc.AudioFrame]()

    async def __anext__(self) -> rtc.AudioFrame:
        return await self.frames.__anext__()


class _Listener(Agent):
    def __init__(self, on_turn: Any) -> None:
        super().__init__(instructions="not-needed")
        self._on_turn = on_turn

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        self._on_turn(new_message.text_content or "")
        raise StopResponse()


def load_script(trace_path: Path) -> list[ScriptStep]:
    trace = json.loads(trace_path.read_text())
    return [ScriptStep(e["after_seconds"], e["event"], e["payload"]) for e in trace["events"]]


async def run_one(item: Item, config: Config, vad: silero.VAD) -> Run:
    run = Run(item=item.id, config=config.name)
    silence = config.silence if item.category not in ("telephony_8k", "non_speech") else 0.75
    trace = item_traces(item) / f"{item.id}@{silence}.json"
    if not trace.exists():
        run.error = f"no trace {trace.name}"
        return run
    samples, rate = read_wav(BENCH / item.path)
    step = round(rate * FRAME_SECONDS)
    t0 = 0.0

    def on_turn(text: str) -> None:
        run.turns.append(Turn(round(time.monotonic() - t0, 3), text))

    async with FakeVoiceittServer(script=load_script(trace)) as server:
        stt = voiceitt.STT(
            app_id=server.app_id,
            api_key=server.api_key,
            api_url=server.api_url,
            socket_url=server.socket_url,
            streaming_vad_min_silence_length=silence,
            session_config=SessionConfig(
                connect_policy=ReconnectPolicy(base_delay=0.05, max_attempts=2)
            ),
        )
        turn_detection: Any = (
            inference.TurnDetector() if config.turn_detection == "model" else config.turn_detection
        )
        handling = TurnHandlingOptions(turn_detection=turn_detection)
        if config.endpointing:
            handling["endpointing"] = config.endpointing  # type: ignore[typeddict-item]
        session: AgentSession = AgentSession(
            stt=stt, vad=vad, turn_handling=handling, aec_warmup_duration=None
        )
        audio = _AudioInput()
        session.input.audio = audio

        @session.on("user_state_changed")
        def _state(ev: Any) -> None:
            if ev.new_state == "speaking":
                run.user_speech_detected = True

        @session.on("user_input_transcribed")
        def _transcript(ev: Any) -> None:
            if ev.is_final:
                run.transcripts.append(ev.transcript)

        await session.start(_Listener(on_turn))
        # Wait until the plugin is connected, so audio timing starts like a live call.
        await server.wait_for(lambda: bool(server.clients) and bool(server.last.options))
        t0 = time.monotonic()
        try:
            for i, offset in enumerate(range(0, len(samples), step)):
                chunk = samples[offset : offset + step]
                audio.frames.send_nowait(rtc.AudioFrame(chunk.tobytes(), rate, 1, len(chunk)))
                delay = t0 + (i + 1) * FRAME_SECONDS - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            quiet = bytes(step * 2)
            for _ in range(round(SETTLE_SECONDS / FRAME_SECONDS)):
                audio.frames.send_nowait(rtc.AudioFrame(quiet, rate, 1, step))
                await asyncio.sleep(FRAME_SECONDS)
        finally:
            await session.aclose()
            await stt.aclose()
    return run


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--configs", nargs="*", help="config names to run")
    parser.add_argument("--only", nargs="*", help="item IDs to run")
    args = parser.parse_args()
    items = load_manifest(args.manifest)
    if args.only:
        items = [i for i in items if i.id in args.only]
    configs = [c for c in CONFIGS if not args.configs or c.name in args.configs]
    vad = silero.VAD.load()
    out = BENCH / "results" / f"livekit-{args.manifest.parent.name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["item"], row["config"]))
    gate = asyncio.Semaphore(args.parallel)

    async def job(item: Item, config: Config) -> None:
        async with gate:
            try:
                run = await run_one(item, config, vad)
            except Exception as e:  # noqa: BLE001 -- record and continue with the grid
                run = Run(item=item.id, config=config.name, error=repr(e))
            with out.open("a") as f:
                f.write(json.dumps(asdict(run)) + "\n")
            print(
                f"{config.name:22} {item.id:10} turns={[(t.end, t.text) for t in run.turns]}"
                + (f" ERROR {run.error}" if run.error else ""),
                flush=True,
            )

    jobs = [(i, c) for c in configs for i in items if (i.id, c.name) not in done]
    print(f"{len(jobs)} runs")
    await asyncio.gather(*(job(i, c) for i, c in jobs))


if __name__ == "__main__":
    asyncio.run(main())
