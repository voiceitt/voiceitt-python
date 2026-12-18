"""Replay the corpus through a Pipecat pipeline and measure its turn-taking.

Pipeline: Silero VAD, the real Voiceitt STT service, a transcript recorder, and Pipecat's
``UserTurnProcessor`` with the configured strategies. Audio goes in real time. Voiceitt itself
is replaced by a local fake server that replays the events recorded from the real API
(``record_traces.py``) at the same points in the audio. No LLM or TTS. Turn ends are taken from
``on_user_turn_stopped``.

    ../../pipecat-voiceitt/.venv/bin/python run_pipecat.py audio/synthetic/manifest.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from corpus import BENCH, Item, item_traces, load_manifest, read_wav
from loguru import logger
from metrics import Run, Turn
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, Frame, InputAudioRawFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_stop import (
    BaseUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from pipecat_voiceitt import VoiceittSTTService

from voiceitt import ReconnectPolicy, SessionConfig
from voiceitt.testing import FakeVoiceittServer, ScriptStep

FRAME_SECONDS = 0.02
SETTLE_SECONDS = 5.0
"""Silence sent after the file, as a live call keeps streaming."""


@dataclass(frozen=True)
class Config:
    name: str
    silence: float
    """Voiceitt ``streaming_vad_min_silence_length`` (selects the recorded trace)."""
    stop: str
    """``smart`` (Smart Turn v3, the Pipecat default) or ``timeout`` (speech timeout)."""
    user_speech_timeout: float = 0.6
    vad_stop_secs: float = 0.2


CONFIGS = [
    Config("smart/0.75", 0.75, "smart"),
    Config("smart/1.25", 1.25, "smart"),
    Config("smart/2.0", 2.0, "smart"),
    Config("timeout0.6/0.75", 0.75, "timeout"),
    Config("timeout1.5/0.75", 0.75, "timeout", user_speech_timeout=1.5),
    Config("timeout2.5/0.75", 0.75, "timeout", user_speech_timeout=2.5),
    Config("timeout0.6/2.0", 2.0, "timeout"),
    Config("timeout1.5/1.25", 1.25, "timeout", user_speech_timeout=1.5),
    Config("smart/3.0", 3.0, "smart"),
    Config("timeout0.6/3.0", 3.0, "timeout"),
    Config("timeout3.5/0.75", 0.75, "timeout", user_speech_timeout=3.5),
]


class _Recorder(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.pending: list[str] = []
        self.finals: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self.pending.append(frame.text)
            self.finals.append(frame.text)
        await self.push_frame(frame, direction)


def stop_strategy(config: Config) -> BaseUserTurnStopStrategy:
    if config.stop == "smart":
        return TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())
    return SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=config.user_speech_timeout)


async def run_one(item: Item, config: Config) -> Run:
    run = Run(item=item.id, config=config.name)
    silence = config.silence if item.category not in ("telephony_8k", "non_speech") else 0.75
    trace_path = item_traces(item) / f"{item.id}@{silence}.json"
    if not trace_path.exists():
        run.error = f"no trace {trace_path.name}"
        return run
    trace = json.loads(trace_path.read_text())
    script = [ScriptStep(e["after_seconds"], e["event"], e["payload"]) for e in trace["events"]]
    samples, rate = read_wav(BENCH / item.path)
    step = round(rate * FRAME_SECONDS)

    async with FakeVoiceittServer(script=script) as server:
        stt = VoiceittSTTService(
            app_id=server.app_id,
            api_key=server.api_key,
            api_url=server.api_url,
            socket_url=server.socket_url,
            session_config=SessionConfig(
                connect_policy=ReconnectPolicy(base_delay=0.05, max_attempts=2)
            ),
            # The plugin derives ttfs_p99_latency from the silence window.
            settings=VoiceittSTTService.Settings(streaming_vad_min_silence_length=silence),
        )
        vad = VADProcessor(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=config.vad_stop_secs))
        )
        turns = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(stop=[stop_strategy(config)])
        )
        recorder = _Recorder()
        worker = PipelineWorker(
            Pipeline([vad, stt, recorder, turns]),
            params=PipelineParams(audio_in_sample_rate=rate),
            cancel_on_idle_timeout=False,
        )
        started = asyncio.Event()
        t0 = 0.0

        @worker.event_handler("on_pipeline_started")
        async def _started(worker: Any, frame: Any) -> None:
            started.set()

        @turns.event_handler("on_user_turn_started")
        async def _turn_started(processor: Any, strategy: Any) -> None:
            run.user_speech_detected = True

        @turns.event_handler("on_user_turn_stopped")
        async def _turn_stopped(processor: Any, strategy: Any) -> None:
            run.turns.append(Turn(round(time.monotonic() - t0, 3), " ".join(recorder.pending)))
            recorder.pending.clear()

        async def feed() -> None:
            nonlocal t0
            await asyncio.wait_for(started.wait(), 10)
            await server.wait_for(lambda: bool(server.clients) and bool(server.last.options))
            t0 = time.monotonic()
            for i, offset in enumerate(range(0, len(samples), step)):
                chunk = samples[offset : offset + step]
                await worker.queue_frame(
                    InputAudioRawFrame(audio=chunk.tobytes(), sample_rate=rate, num_channels=1)
                )
                delay = t0 + (i + 1) * FRAME_SECONDS - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            quiet = bytes(step * 2)
            for _ in range(round(SETTLE_SECONDS / FRAME_SECONDS)):
                await worker.queue_frame(
                    InputAudioRawFrame(audio=quiet, sample_rate=rate, num_channels=1)
                )
                await asyncio.sleep(FRAME_SECONDS)
            await worker.queue_frame(EndFrame())

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), feed())
    run.transcripts = recorder.finals
    return run


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--configs", nargs="*", help="config names to run")
    parser.add_argument("--only", nargs="*", help="item IDs to run")
    args = parser.parse_args()
    logger.remove()
    logger.add(lambda m: print(m, end=""), level="WARNING")
    items = load_manifest(args.manifest)
    if args.only:
        items = [i for i in items if i.id in args.only]
    configs = [c for c in CONFIGS if not args.configs or c.name in args.configs]
    out = BENCH / "results" / f"pipecat-{args.manifest.parent.name}.jsonl"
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
                run = await run_one(item, config)
            except Exception as e:  # noqa: BLE001 -- record and continue with the grid
                run = Run(item=item.id, config=config.name, error=repr(e))
            with out.open("a") as f:
                f.write(json.dumps(asdict(run)) + "\n")
            print(
                f"{config.name:18} {item.id:10} turns={[(t.end, t.text) for t in run.turns]}"
                + (f" ERROR {run.error}" if run.error else ""),
                flush=True,
            )

    jobs = [(i, c) for c in configs for i in items if (i.id, c.name) not in done]
    print(f"{len(jobs)} runs")
    await asyncio.gather(*(job(i, c) for i, c in jobs))


if __name__ == "__main__":
    asyncio.run(main())
