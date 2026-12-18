from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from voiceitt import (
    Event,
    RecognitionOptions,
    RecognitionSession,
    ReconnectPolicy,
    SessionConfig,
    TokenProvider,
)
from voiceitt.testing import FakeVoiceittServer

FAST = ReconnectPolicy(base_delay=0.01, max_delay=0.02, max_attempts=3)


@pytest.fixture
async def server() -> AsyncIterator[FakeVoiceittServer]:
    async with FakeVoiceittServer() as fake:
        yield fake


SessionFactory = Callable[..., RecognitionSession]


@pytest.fixture
async def make_session(server: FakeVoiceittServer) -> AsyncIterator[SessionFactory]:
    sessions: list[RecognitionSession] = []
    providers: list[TokenProvider] = []

    def factory(**overrides: Any) -> RecognitionSession:
        config_args: dict[str, Any] = {
            "socket_url": server.socket_url,
            "connect_timeout": 2.0,
            "ready_timeout": 2.0,
            "connect_policy": FAST,
            "reconnect_policy": FAST,
            "drain_timeout": 1.0,
        }
        config_args.update(overrides.pop("config", {}))
        provider = overrides.pop("token_provider", None)
        if provider is None:
            provider = server.token_provider()
            providers.append(provider)
        session = RecognitionSession(
            token_provider=provider,
            options=overrides.pop("options", None) or RecognitionOptions(),
            config=SessionConfig(**config_args),
            **overrides,
        )
        sessions.append(session)
        return session

    yield factory
    for session in sessions:
        await session.aclose()
    for provider in providers:
        await provider.aclose()


class EventCollector:
    """Consumes session events in the background."""

    def __init__(self, session: RecognitionSession) -> None:
        self.events: list[Event] = []
        self._changed = asyncio.Event()
        self._task = asyncio.create_task(self._run(session))

    async def _run(self, session: RecognitionSession) -> None:
        async for event in session.events():
            self.events.append(event)
            self._changed.set()

    def of(self, kind: type) -> list[Any]:
        return [e for e in self.events if isinstance(e, kind)]

    async def wait_for(self, predicate: Callable[[], bool], timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            self._changed.clear()
            if predicate():
                return
            await asyncio.wait_for(self._changed.wait(), max(0.0, deadline - loop.time()))

    async def done(self, timeout: float = 5.0) -> None:
        await asyncio.wait_for(self._task, timeout)


def pcm_silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(16000 * seconds)
