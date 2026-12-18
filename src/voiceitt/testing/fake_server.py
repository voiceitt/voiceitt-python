"""A local fake of the Voiceitt Speech API for tests.

It serves the HTTP auth endpoints and a Socket.IO recognition endpoint on ``127.0.0.1``, records
everything clients send, and lets a test emit any server event. It reproduces the event sequences
of the real service (readiness, errors, shutdown notices, connection refusals); it does not
recognise speech. A ``script`` can emit results once a client has streamed a given amount of audio.

Example::

    async with FakeVoiceittServer() as server:
        session = RecognitionSession(
            credentials=server.credentials,
            config=SessionConfig(socket_url=server.socket_url),
            token_provider=server.token_provider(),
        )
        await session.start()
        await server.emit(server.clients[-1], "recognition", {"text": "hello", "segment_id": 0})
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import socketio
from aiohttp import web

from ..audio import SAMPLE_RATE, SAMPLE_WIDTH
from ..auth import AppCredentials, TokenProvider

DEFAULT_READY_EVENTS: tuple[str, ...] = ("model_loading", "model_ready", "connection_ready")


@dataclass(frozen=True)
class ScriptStep:
    """Emit ``event`` with ``payload`` once a client has streamed ``after_seconds`` of audio."""

    after_seconds: float
    event: str
    payload: Any = None


@dataclass
class FakeClient:
    """What the fake server saw from one connection."""

    sid: str
    auth: dict[str, Any]
    options: list[dict[str, Any]] = field(default_factory=list)
    audio: bytearray = field(default_factory=bytearray)
    audio_types: list[str] = field(default_factory=list)
    received: list[str] = field(default_factory=list)
    """Names of every event received, in order (audio included)."""
    tokens: list[str] = field(default_factory=list)
    """Tokens received with ``refresh_token``."""
    connected: bool = True
    script: deque[ScriptStep] = field(default_factory=deque)

    @property
    def audio_seconds(self) -> float:
        """Seconds of ``int16`` audio received."""
        return len(self.audio) / (SAMPLE_WIDTH * SAMPLE_RATE)


class FakeVoiceittServer:
    """Fake Voiceitt HTTP and Socket.IO API.

    Args:
        app_id: Accepted App ID.
        api_key: Accepted API key.
        token_lifetime: Lifetime of issued tokens, in seconds.
        ready_events: Events emitted after a client connects. Use an empty tuple for a server
            that never becomes ready.
        ready_delay: Seconds between connect and the ready events.
        script: Default script for every new client.
    """

    def __init__(
        self,
        *,
        app_id: str = "test-app",
        api_key: str = "test-key",
        token_lifetime: float = 3600.0,
        ready_events: Sequence[str] = DEFAULT_READY_EVENTS,
        ready_delay: float = 0.0,
        script: Sequence[ScriptStep] = (),
    ) -> None:
        self.app_id = app_id
        self.api_key = api_key
        self.token_lifetime = token_lifetime
        self.ready_events = tuple(ready_events)
        self.ready_delay = ready_delay
        self.script = tuple(script)

        self.clients: list[FakeClient] = []
        self.logins = 0
        self.refreshes = 0
        self.valid_tokens: set[str] = set()
        self.valid_refresh_tokens: set[str] = set()
        self.refuse_connections: deque[str] = deque()
        """Messages to refuse the next connection attempts with, e.g. ``"Capacity exceeded"``."""
        self.set_options_errors: deque[dict[str, Any]] = deque()
        """Error payloads to answer the next ``set_options`` events with."""
        self.refuse_refresh = False

        self._counter = itertools.count(1)
        self._by_sid: dict[str, FakeClient] = {}
        self._changed = asyncio.Condition()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._runner: web.AppRunner | None = None
        self._port = 0
        self._sio = socketio.AsyncServer(
            async_mode="aiohttp", max_http_buffer_size=16 * 1024 * 1024
        )
        self._register()

    # --- lifecycle ------------------------------------------------------------------------

    async def __aenter__(self) -> FakeVoiceittServer:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def start(self) -> None:
        """Start listening on a free local port."""
        app = web.Application()
        app.router.add_post("/v1/auth/login/user_id", self._login)
        app.router.add_post("/v1/auth/refresh_token", self._refresh)
        app.router.add_get("/resetCookies", self._reset_cookies)
        self._sio.attach(app, socketio_path="socket.io")
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self._port = int(self._runner.addresses[0][1])

    async def aclose(self) -> None:
        """Disconnect every client and stop."""
        for client in self.clients:
            if client.connected:
                await self._sio.disconnect(client.sid)
        for task in list(self._tasks):
            task.cancel()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    # --- addresses and credentials --------------------------------------------------------

    @property
    def url(self) -> str:
        """Base URL for both the HTTP API and Socket.IO."""
        return f"http://127.0.0.1:{self._port}"

    api_url = url
    socket_url = url

    @property
    def credentials(self) -> AppCredentials:
        """Credentials the server accepts."""
        return AppCredentials(app_id=self.app_id, api_key=self.api_key)

    def token_provider(self, *, refresh_margin: float = 0.0) -> TokenProvider:
        """A token provider pointed at this server."""
        return TokenProvider(self.credentials, api_url=self.url, refresh_margin=refresh_margin)

    def revoke_tokens(self) -> None:
        """Make every issued token invalid, as if they had expired."""
        self.valid_tokens.clear()

    # --- driving clients ------------------------------------------------------------------

    @property
    def last(self) -> FakeClient:
        """The most recent client."""
        return self.clients[-1]

    async def emit(self, client: FakeClient, event: str, payload: Any = None) -> None:
        """Send a server event to one client."""
        await self._sio.emit(event, payload, to=client.sid)

    async def disconnect(self, client: FakeClient) -> None:
        """Drop a client from the server side."""
        await self._sio.disconnect(client.sid)

    async def pre_shutdown(self, client: FakeClient, grace: float = 30.0) -> None:
        """Send ``pre_shutdown`` with a grace period."""
        await self.emit(
            client,
            "pre_shutdown",
            {"message": "Server shutting down", "shutdown_grace_period_seconds": grace},
        )

    async def shutdown(self, client: FakeClient) -> None:
        """Send ``shutdown`` and drop the client, as the real server does."""
        await self.emit(client, "shutdown", {"message": "Server shut down"})
        await asyncio.sleep(0.05)
        await self.disconnect(client)

    async def wait_for(self, predicate: Callable[[], bool], timeout: float = 5.0) -> None:
        """Wait until ``predicate()`` holds after some client activity.

        Raises:
            TimeoutError: If it does not hold within ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        async with self._changed:
            while not predicate():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("condition not met")
                try:
                    await asyncio.wait_for(self._changed.wait(), remaining)
                except asyncio.TimeoutError:
                    raise TimeoutError("condition not met") from None

    # --- HTTP -----------------------------------------------------------------------------

    def _issue(self) -> dict[str, Any]:
        n = next(self._counter)
        token, refresh = f"token-{n}", f"refresh-{n}"
        self.valid_tokens.add(token)
        self.valid_refresh_tokens.add(refresh)
        now_ms = time.time() * 1000
        return {
            "token": token,
            "token_expires_at": now_ms + self.token_lifetime * 1000,
            "refresh_token": refresh,
            "refresh_token_expires_at": now_ms + 30 * 24 * 3600 * 1000,
        }

    async def _login(self, request: web.Request) -> web.Response:
        body = await request.json()
        if body.get("app_id") != self.app_id or body.get("api_key") != self.api_key:
            return web.Response(status=403)
        self.logins += 1
        return web.json_response(self._issue())

    async def _refresh(self, request: web.Request) -> web.Response:
        body = await request.json()
        refresh = body.get("refresh_token")
        if self.refuse_refresh or refresh not in self.valid_refresh_tokens:
            return web.Response(status=403)
        self.valid_refresh_tokens.discard(refresh)
        self.refreshes += 1
        return web.json_response(self._issue())

    async def _reset_cookies(self, _: web.Request) -> web.Response:
        return web.Response(status=200)

    # --- Socket.IO ------------------------------------------------------------------------

    def _register(self) -> None:
        sio = self._sio

        @sio.event  # type: ignore[untyped-decorator]
        async def connect(sid: str, _environ: dict[str, Any], auth: Any) -> None:
            if self.refuse_connections:
                raise socketio.exceptions.ConnectionRefusedError(self.refuse_connections.popleft())
            token = auth.get("token") if isinstance(auth, dict) else None
            if token not in self.valid_tokens:
                raise socketio.exceptions.ConnectionRefusedError("authentication failed")
            client = FakeClient(sid=sid, auth=dict(auth), script=deque(self.script))
            self.clients.append(client)
            self._by_sid[sid] = client
            self._spawn(self._announce_ready(client))
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def disconnect(sid: str, *_: Any) -> None:
            client = self._by_sid.get(sid)
            if client is not None:
                client.connected = False
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def set_options(sid: str, payload: dict[str, Any]) -> None:
            client = self._record(sid, "set_options")
            client.options.append(dict(payload))
            if self.set_options_errors:
                await self._sio.emit("error", self.set_options_errors.popleft(), to=sid)
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def stream_audio_samples(sid: str, data: bytes, data_type: str) -> None:
            client = self._record(sid, "stream_audio_samples")
            client.audio.extend(data)
            client.audio_types.append(data_type)
            while client.script and client.audio_seconds >= client.script[0].after_seconds:
                step = client.script.popleft()
                await self._sio.emit(step.event, step.payload, to=sid)
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def stop_stream_processing(sid: str) -> None:
            self._record(sid, "stop_stream_processing")
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def refresh_token(sid: str, payload: dict[str, Any]) -> None:
            client = self._record(sid, "refresh_token")
            token = payload.get("token") if isinstance(payload, dict) else None
            client.tokens.append(str(token))
            if token not in self.valid_tokens:
                await self._sio.emit(
                    "error",
                    {
                        "code": 1001,
                        "message": "Failed to log in",
                        "message_dev": "authentication failed",
                    },
                    to=sid,
                )
                self._spawn(self._disconnect_later(sid))
            await self._notify()

        @sio.event  # type: ignore[untyped-decorator]
        async def disconnect_request(sid: str) -> None:
            self._record(sid, "disconnect_request")
            self._spawn(self._disconnect_later(sid))
            await self._notify()

    def _record(self, sid: str, event: str) -> FakeClient:
        client = self._by_sid[sid]
        client.received.append(event)
        return client

    async def _announce_ready(self, client: FakeClient) -> None:
        # Let the client finish its namespace handshake first, as the real server does.
        await asyncio.sleep(max(self.ready_delay, 0.01))
        for event in self.ready_events:
            if not client.connected:
                return
            await self._sio.emit(event, to=client.sid)

    async def _disconnect_later(self, sid: str) -> None:
        await asyncio.sleep(0.05)
        await self._sio.disconnect(sid)

    async def _notify(self) -> None:
        async with self._changed:
            self._changed.notify_all()

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
