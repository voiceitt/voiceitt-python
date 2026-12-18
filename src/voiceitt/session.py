"""A recognition session: one logical audio stream that survives reconnects.

The session owns the connection to the recognition server for as long as the caller streams, e.g.
one phone call. It connects with retries, keeps the token fresh, reconnects when the connection is
lost, and moves to another server instance before the current one shuts down. Audio pushed while no
connection is ready is buffered (bounded) and replayed.

Usage::

    session = RecognitionSession(credentials=AppCredentials.from_env())
    await session.start()          # connect early: loading the model takes a few seconds
    async for event in session.events():
        ...
    await session.send_audio(pcm16_mono_16khz)
    await session.aclose()

A session holds one model slot on the server from :meth:`start` until :meth:`aclose`, whether or
not audio is flowing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from ._constants import (
    CONNECT_TIMEOUT_S,
    ENV_SOCKET_URL,
    READY_TIMEOUT_S,
    SOCKET_URL,
    SOCKETIO_PATH,
)
from ._transcript import SegmentAssembler, join_words
from .audio import CHUNK_SAMPLES, SAMPLE_RATE, PcmChunker, downmix_to_mono, pcm_seconds
from .auth import AppCredentials, TokenProvider
from .connection import ConnectionSettings, VoiceittConnection
from .errors import ErrorReason, VoiceittError, error_from_payload
from .events import (
    Event,
    Final,
    Interim,
    Ready,
    Reconnecting,
    SegmentClosed,
    SegmentId,
    SessionError,
    SpeechEnded,
    SpeechStarted,
    Usage,
)
from .options import RecognitionOptions

logger = logging.getLogger("voiceitt.session")

_SEGMENT_HISTORY = 8


@dataclass(frozen=True)
class ReconnectPolicy:
    """Exponential backoff with jitter, capped in attempts.

    The delay before retry ``n`` (from 0) is ``min(base_delay * 2**n, max_delay)`` scaled by a
    random factor in ``[0.5, 1.0]``: the jitter keeps rejected clients from returning in lockstep,
    and the lower bound keeps the first retry from hitting a server that just said it was full.

    Attributes:
        base_delay: First delay in seconds.
        max_delay: Delay ceiling in seconds.
        max_attempts: Retries before giving up.
    """

    base_delay: float = 2.0
    max_delay: float = 60.0
    max_attempts: int = 6

    def delay(self, attempt: int) -> float:
        """Delay in seconds before retry number ``attempt``."""
        backoff = min(self.base_delay * float(2**attempt), self.max_delay)
        return backoff * (0.5 + random.random() * 0.5)


@dataclass(frozen=True)
class SessionConfig:
    """Session tuning. Defaults suit a voice agent.

    Attributes:
        socket_url: Recognition server URL. Defaults to ``VOICEITT_SOCKET_URL`` or production.
        socketio_path: Socket.IO path.
        connect_timeout: Seconds allowed for the handshake.
        ready_timeout: Seconds allowed from handshake to ready.
        connect_policy: Retries for the first connection (the JavaScript SDK's policy).
        reconnect_policy: Retries after a connection was lost mid-stream. Shorter, because a
            caller is waiting.
        audio_buffer_seconds: Audio kept while no connection is ready. Oldest audio is dropped
            beyond this.
        usage_interval_seconds: Emit a :class:`~voiceitt.events.Usage` event per this much audio.
        drain_timeout: When moving to a new instance, how long to wait for the old connection's
            last final transcript before closing it.
        drain_silence_seconds: Silence sent to the old connection when moving, so the server's
            own silence detection closes the open segment and returns its final transcript.
            Must exceed ``streaming_vad_min_silence_length`` (server default 0.75 s).
    """

    socket_url: str | None = None
    socketio_path: str = SOCKETIO_PATH
    connect_timeout: float = CONNECT_TIMEOUT_S
    ready_timeout: float = READY_TIMEOUT_S
    connect_policy: ReconnectPolicy = field(default_factory=ReconnectPolicy)
    reconnect_policy: ReconnectPolicy = field(
        default_factory=lambda: ReconnectPolicy(base_delay=1.0, max_delay=10.0, max_attempts=6)
    )
    audio_buffer_seconds: float = 10.0
    usage_interval_seconds: float = 5.0
    drain_timeout: float = 5.0
    drain_silence_seconds: float = 1.0

    def connection_settings(self) -> ConnectionSettings:
        """Settings for each connection the session opens."""
        return ConnectionSettings(
            socket_url=self.socket_url or os.environ.get(ENV_SOCKET_URL) or SOCKET_URL,
            socketio_path=self.socketio_path,
            connect_timeout=self.connect_timeout,
            ready_timeout=self.ready_timeout,
        )


@dataclass(frozen=True)
class LatencySample:
    """One latency measurement.

    Attributes:
        kind: ``"first_interim"``: from speech start to the segment's first interim.
            ``"final_after_speech_end"``: from speech end to the segment's final.
        seconds: The measured latency.
        segment: The segment it belongs to.
    """

    kind: Literal["first_interim", "final_after_speech_end"]
    seconds: float
    segment: SegmentId


@dataclass
class MetricsHooks:
    """Callbacks for latency metrics.

    Speech start and end are taken from :meth:`RecognitionSession.mark_speech_started` and
    :meth:`RecognitionSession.mark_speech_ended` when the caller has its own voice activity
    detection, and from the server's speech events otherwise.
    """

    on_latency: Callable[[LatencySample], None] | None = None


class RecognitionSession:
    """Streams audio to Voiceitt and yields transcription events.

    Args:
        credentials: Application credentials. Read from the environment when omitted and no
            ``token_provider`` is given.
        token_provider: Shared token provider. The session does not close a provider it did not
            create.
        options: Recognition options. ``save_audio`` is off by default.
        config: Session tuning.
        metrics: Latency callbacks.
    """

    def __init__(
        self,
        *,
        credentials: AppCredentials | None = None,
        token_provider: TokenProvider | None = None,
        options: RecognitionOptions | None = None,
        config: SessionConfig | None = None,
        metrics: MetricsHooks | None = None,
    ) -> None:
        if token_provider is None:
            token_provider = TokenProvider(credentials or AppCredentials.from_env())
            self._owns_tokens = True
        else:
            self._owns_tokens = False
        self._tokens = token_provider
        self._options = options or RecognitionOptions()
        self._config = config or SessionConfig()
        self._settings = self._config.connection_settings()
        self._metrics = metrics or MetricsHooks()

        self._events: asyncio.Queue[Event | None] = asyncio.Queue()
        self._inbox: asyncio.Queue[tuple[int, str, Any]] = asyncio.Queue()
        self._connections: dict[int, VoiceittConnection] = {}
        self._assemblers: dict[int, SegmentAssembler] = {}
        self._offsets: dict[int, float] = {}
        self._started_segments: dict[int, deque[int]] = {}
        self._open_segments: dict[int, set[int]] = {}
        self._active: VoiceittConnection | None = None
        self._next_id = 0

        self._chunker = PcmChunker()
        self._buffer: deque[bytes] = deque()
        self._buffer_seconds = 0.0
        self._audio_seconds = 0.0
        self._usage_pending = 0.0
        self._send_lock = asyncio.Lock()

        self._pump_task: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[Any]] = set()
        self._drain_waiters: dict[int, asyncio.Event] = {}
        self._transition: asyncio.Task[None] | None = None
        self._options_pending = False
        self._started = False
        self._closed = False

        self._caller_vad = False
        self._speech_start_ref: float | None = None
        self._speech_end_ref: float | None = None

    @property
    def options(self) -> RecognitionOptions:
        """Current recognition options."""
        return self._options

    @property
    def is_ready(self) -> bool:
        """Whether audio goes straight to a ready connection (rather than to the buffer)."""
        return self._active is not None and self._active.is_open

    async def start(self) -> None:
        """Connect and wait until the server is ready to stream.

        Call this as early as possible (e.g. when the call starts): loading the model takes a few
        seconds. Idempotent.

        Raises:
            VoiceittError: When no connection could be established. The session is closed then.
        """
        if self._closed:
            raise VoiceittError(ErrorReason.CLOSED, "Session is closed")
        if self._started:
            return
        self._started = True
        self._tokens.add_listener(self._on_token)
        self._pump_task = asyncio.create_task(self._pump())
        try:
            connection = await self._connect_with_retries(self._config.connect_policy)
        except VoiceittError:
            await self.aclose()
            raise
        await self._activate(connection)

    async def events(self) -> AsyncIterator[Event]:
        """Yield session events until the session closes. Use from a single consumer."""
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    async def send_audio(
        self, pcm: bytes, *, sample_rate: int = SAMPLE_RATE, channels: int = 1
    ) -> None:
        """Queue audio for recognition.

        Args:
            pcm: Little-endian ``int16`` PCM.
            sample_rate: Must be 16000. Resample before calling.
            channels: Interleaved channel count; averaged to mono.

        Raises:
            ValueError: If the sample rate is not 16 kHz.
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Voiceitt accepts {SAMPLE_RATE} Hz audio only, got {sample_rate} Hz")
        if self._closed:
            return
        for chunk in self._chunker.push(downmix_to_mono(pcm, channels)):
            await self._send_chunk(chunk)

    async def update_options(self, **changes: Any) -> None:
        """Change recognition options. Applied to the live connection and to future ones.

        Accepts the field names of :class:`~voiceitt.RecognitionOptions`.
        """
        self._options = self._options.with_changes(**changes)
        active = self._active
        if active is not None and active.is_open:
            await active.set_options(self._options.to_payload())

    def mark_speech_started(self, at: float | None = None) -> None:
        """Tell the session the caller's VAD detected speech (for latency metrics).

        Args:
            at: ``time.monotonic()`` of the speech start. Defaults to now.
        """
        self._caller_vad = True
        self._speech_start_ref = time.monotonic() if at is None else at

    def mark_speech_ended(self, at: float | None = None) -> None:
        """Tell the session the caller's VAD detected the end of speech (for latency metrics).

        Args:
            at: ``time.monotonic()`` of the speech end. Defaults to now.
        """
        self._caller_vad = True
        self._speech_end_ref = time.monotonic() if at is None else at

    async def aclose(self) -> None:
        """Close the session and release the server's model slot. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._active = None
        current = asyncio.current_task()
        transition = self._transition
        if transition is not None and transition is not current and not transition.done():
            transition.cancel()
        self._tokens.remove_listener(self._on_token)
        connections = list(self._connections.values())
        self._connections.clear()
        await asyncio.gather(*(c.close() for c in connections), return_exceptions=True)
        if self._owns_tokens:
            await self._tokens.aclose()
        self._events.put_nowait(None)
        pump = self._pump_task
        if pump is not None and pump is not current and not pump.done():
            pump.cancel()

    # --- connecting -----------------------------------------------------------------------

    async def _connect_with_retries(self, policy: ReconnectPolicy) -> VoiceittConnection:
        refreshed = False
        attempt = 0
        while True:
            if self._closed:
                raise VoiceittError(ErrorReason.CLOSED, "Session is closed")
            try:
                return await self._open_connection()
            except VoiceittError as error:
                if error.reason is ErrorReason.AUTH_FAILED and not refreshed:
                    # Once per run: if a fresh token is refused too, another one will not help.
                    refreshed = True
                    try:
                        await self._tokens.force_refresh()
                        continue
                    except VoiceittError as refresh_error:
                        error = refresh_error
                if not error.retryable:
                    raise
                if attempt >= policy.max_attempts:
                    raise VoiceittError(
                        ErrorReason.GAVE_UP,
                        f"Giving up after {attempt} retries: {error.message}",
                        code=error.code,
                    ) from error
                delay = policy.delay(attempt)
                attempt += 1
                logger.warning(
                    "voiceitt connection attempt failed, retrying",
                    extra={"reason": error.reason.value, "retry_in_s": round(delay, 2)},
                )
                await asyncio.sleep(delay)

    async def _open_connection(self) -> VoiceittConnection:
        tokens = await self._tokens.get_tokens()
        self._next_id += 1
        connection = VoiceittConnection(self._next_id, self._settings, self._on_connection_event)
        self._connections[connection.id] = connection
        self._assemblers[connection.id] = SegmentAssembler()
        self._started_segments[connection.id] = deque(maxlen=_SEGMENT_HISTORY)
        self._open_segments[connection.id] = set()
        options = self._options
        try:
            seconds = await connection.open(
                tokens.token, tokens.refresh_token, options.to_payload()
            )
        except BaseException:
            self._forget(connection)
            raise
        if self._closed:
            await connection.close()
            raise VoiceittError(ErrorReason.CLOSED, "Session is closed")
        if self._options != options:
            # Options changed while this connection was opening.
            await connection.set_options(self._options.to_payload())
        self._emit(Ready(connection=connection.id, connect_seconds=seconds))
        return connection

    async def _activate(self, connection: VoiceittConnection) -> None:
        async with self._send_lock:
            self._active = connection
            self._offsets[connection.id] = self._audio_seconds
            while self._buffer and connection.is_open:
                chunk = self._buffer[0]
                try:
                    await connection.send_audio(chunk)
                except VoiceittError:
                    break
                self._buffer.popleft()
                self._buffer_seconds -= pcm_seconds(chunk)
                self._account(chunk)

    def _forget(self, connection: VoiceittConnection) -> None:
        self._connections.pop(connection.id, None)
        if self._active is connection:
            self._active = None
        # Segments left open on a lost connection get no result; close them for consumers.
        for index in sorted(self._open_segments.pop(connection.id, set())):
            self._emit(SegmentClosed(segment=SegmentId(connection.id, index)))

    async def _close_connection(self, connection: VoiceittConnection) -> None:
        self._forget(connection)
        await connection.close()

    # --- audio ----------------------------------------------------------------------------

    async def _send_chunk(self, chunk: bytes) -> None:
        async with self._send_lock:
            active = self._active
            if active is not None and active.is_open and not self._buffer:
                try:
                    await active.send_audio(chunk)
                except VoiceittError as error:
                    self._buffer_chunk(chunk)
                    self._start_reconnect(active, error)
                    return
                self._account(chunk)
            else:
                self._buffer_chunk(chunk)

    def _buffer_chunk(self, chunk: bytes) -> None:
        self._buffer.append(chunk)
        self._buffer_seconds += pcm_seconds(chunk)
        dropped = 0.0
        while self._buffer_seconds > self._config.audio_buffer_seconds and len(self._buffer) > 1:
            old = self._buffer.popleft()
            self._buffer_seconds -= pcm_seconds(old)
            dropped += pcm_seconds(old)
        if dropped:
            logger.warning(
                "voiceitt audio buffer full, dropping oldest audio",
                extra={"dropped_s": round(dropped, 3)},
            )

    def _account(self, chunk: bytes) -> None:
        seconds = pcm_seconds(chunk)
        self._audio_seconds += seconds
        self._usage_pending += seconds
        if self._usage_pending >= self._config.usage_interval_seconds:
            self._emit(Usage(audio_seconds=self._usage_pending))
            self._usage_pending = 0.0

    # --- server events --------------------------------------------------------------------

    def _on_connection_event(self, connection_id: int, name: str, payload: Any) -> None:
        self._inbox.put_nowait((connection_id, name, payload))

    async def _pump(self) -> None:
        while True:
            connection_id, name, payload = await self._inbox.get()
            try:
                await self._dispatch(connection_id, name, payload)
            except Exception:
                logger.exception("failed to handle voiceitt event", extra={"event": name})
            if self._closed:
                return

    async def _dispatch(self, connection_id: int, name: str, payload: Any) -> None:
        connection = self._connections.get(connection_id)
        if connection is None or self._closed:
            return
        data: dict[str, Any] = payload if isinstance(payload, dict) else {}
        if name == "start_of_speech":
            index = _segment_index(data)
            if index is not None:
                self._start_segment(connection_id, index)
        elif name == "partial_recognition":
            self._on_partial(connection_id, data)
        elif name == "end_of_speech":
            index = _segment_index(data)
            if index is not None and index in self._started_segments[connection_id]:
                if not self._caller_vad:
                    self._speech_end_ref = time.monotonic()
                self._emit(SpeechEnded(segment=SegmentId(connection_id, index)))
        elif name == "recognition":
            self._on_final(connection_id, data)
        elif name == "error":
            await self._on_error(connection, error_from_payload(payload))
        elif name == "pre_shutdown":
            grace = data.get("shutdown_grace_period_seconds")
            logger.info("voiceitt server shutting down soon, moving", extra={"grace_s": grace})
            self._start_migration(connection)
        elif name in ("shutdown", "reset_alb_cookies", "critical_error", "disconnect"):
            reason = ErrorReason.DISCONNECTED if name == "disconnect" else ErrorReason.SHUTTING_DOWN
            self._on_lost(connection, VoiceittError(reason, f"Server sent {name}"))

    def _start_segment(self, connection_id: int, index: int) -> None:
        started = self._started_segments[connection_id]
        if index in started:
            return
        started.append(index)
        self._open_segments[connection_id].add(index)
        if not self._caller_vad:
            self._speech_start_ref = time.monotonic()
        self._emit(SpeechStarted(segment=SegmentId(connection_id, index)))

    def _on_partial(self, connection_id: int, data: dict[str, Any]) -> None:
        index = _segment_index(data)
        if index is None:
            return
        stable, unstable = self._assemblers[connection_id].partial(
            index, _text(data.get("text")), _text(data.get("unstable_text"))
        )
        if not stable and not unstable:
            return
        self._start_segment(connection_id, index)
        segment = SegmentId(connection_id, index)
        self._measure("first_interim", self._speech_start_ref, segment)
        self._speech_start_ref = None
        self._emit(
            Interim(
                segment=segment,
                text=join_words(stable, unstable),
                stable_text=stable,
                unstable_text=unstable,
            )
        )

    def _on_final(self, connection_id: int, data: dict[str, Any]) -> None:
        index = _segment_index(data)
        if index is None:
            return
        self._assemblers[connection_id].close(index)
        text = _text(data.get("text")).strip()
        segment = SegmentId(connection_id, index)
        if text:
            self._start_segment(connection_id, index)
            self._measure("final_after_speech_end", self._speech_end_ref, segment)
            self._speech_end_ref = None
            self._emit(
                Final(
                    segment=segment,
                    text=text,
                    start_time=_float(data.get("start_time")),
                    end_time=_float(data.get("end_time")),
                    stream_offset=self._offsets.get(connection_id, 0.0),
                )
            )
        if index in self._open_segments[connection_id]:
            self._emit(SegmentClosed(segment=segment))
        self._close_segment(connection_id, index)

    def _close_segment(self, connection_id: int, index: int) -> None:
        open_segments = self._open_segments[connection_id]
        open_segments.discard(index)
        if open_segments:
            return
        waiter = self._drain_waiters.get(connection_id)
        if waiter is not None:
            waiter.set()
        active = self._active
        if self._options_pending and active is not None and active.id == connection_id:
            self._spawn(self._apply_pending_options(active))

    async def _apply_pending_options(self, connection: VoiceittConnection) -> None:
        if not self._options_pending or not connection.is_open:
            return
        if self._open_segments.get(connection.id):
            return
        try:
            await connection.stop_stream_processing()
            await connection.set_options(self._options.to_payload())
        finally:
            self._options_pending = False

    async def _on_error(self, connection: VoiceittConnection, error: VoiceittError) -> None:
        if error.reason is ErrorReason.OPTIONS_LOCKED and not self._options_pending:
            # Options cannot change while a stream runs. Ending the stream drops the text of an
            # open segment, so wait until none is open, then end the stream and apply them.
            self._options_pending = True
            if not self._open_segments.get(connection.id):
                await self._apply_pending_options(connection)
            return
        if error.retryable:
            # The server drops the connection after these; reconnecting handles them.
            self._emit(SessionError(error=error, fatal=False))
            return
        await self._fail(error)

    async def _fail(self, error: VoiceittError) -> None:
        logger.error("voiceitt session failed", extra={"reason": error.reason.value})
        self._emit(SessionError(error=error, fatal=True))
        await self.aclose()

    def _measure(
        self,
        kind: Literal["first_interim", "final_after_speech_end"],
        reference: float | None,
        segment: SegmentId,
    ) -> None:
        if reference is None or self._metrics.on_latency is None:
            return
        sample = LatencySample(
            kind=kind, seconds=max(0.0, time.monotonic() - reference), segment=segment
        )
        try:
            self._metrics.on_latency(sample)
        except Exception:
            logger.exception("latency hook failed")

    # --- reconnect and migration ----------------------------------------------------------

    def _on_lost(self, connection: VoiceittConnection, error: VoiceittError) -> None:
        if self._active is connection:
            self._start_reconnect(connection, error)
        else:
            # A connection being drained after a move, or a stale one.
            self._spawn(self._close_connection(connection))

    def _start_reconnect(self, connection: VoiceittConnection, error: VoiceittError) -> None:
        if self._closed:
            return
        if self._active is connection:
            self._active = None
        if self._transition is not None and not self._transition.done():
            # A move is already opening a new connection; it will take over.
            self._spawn(self._close_connection(connection))
            return
        self._emit(Reconnecting(error=error))
        self._transition = asyncio.create_task(self._reconnect(connection))

    async def _reconnect(self, old: VoiceittConnection) -> None:
        await self._close_connection(old)
        try:
            connection = await self._connect_with_retries(self._config.reconnect_policy)
        except VoiceittError as error:
            if error.reason is not ErrorReason.CLOSED:
                await self._fail(error)
            return
        await self._activate(connection)

    def _start_migration(self, connection: VoiceittConnection) -> None:
        if self._closed or self._active is not connection:
            return
        if self._transition is not None and not self._transition.done():
            return
        self._emit(
            Reconnecting(
                error=VoiceittError(ErrorReason.SHUTTING_DOWN, "Server instance shutting down")
            )
        )
        self._transition = asyncio.create_task(self._migrate(connection))

    async def _migrate(self, old: VoiceittConnection) -> None:
        """Make before break: open the new connection while the old one keeps streaming."""
        try:
            new = await self._connect_with_retries(self._config.reconnect_policy)
        except VoiceittError as error:
            if error.reason is ErrorReason.CLOSED:
                return
            if self._active is old and old.is_open:
                # Keep the old connection; the coming `shutdown` triggers a plain reconnect.
                self._emit(SessionError(error=error, fatal=False))
                return
            await self._fail(error)
            return
        await self._activate(new)
        if old.is_open and self._open_segments.get(old.id):
            # Let the server's own silence detection close the open segment: unlike
            # `stop_stream_processing`, that returns its final transcript.
            await self._send_drain_silence(old)
            if self._open_segments.get(old.id):
                drained = asyncio.Event()
                self._drain_waiters[old.id] = drained
                try:
                    await asyncio.wait_for(drained.wait(), self._config.drain_timeout)
                except asyncio.TimeoutError:
                    logger.info("voiceitt old connection did not drain in time")
                finally:
                    self._drain_waiters.pop(old.id, None)
        await self._close_connection(old)

    async def _send_drain_silence(self, connection: VoiceittConnection) -> None:
        chunk = bytes(CHUNK_SAMPLES * 2)
        remaining = self._config.drain_silence_seconds
        while remaining > 0 and connection.is_open:
            try:
                await connection.send_audio(chunk)
            except VoiceittError:
                return
            remaining -= pcm_seconds(chunk)

    # --- helpers --------------------------------------------------------------------------

    async def _on_token(self, token: str) -> None:
        for connection in list(self._connections.values()):
            if connection.is_open:
                await connection.refresh_token(token)

    def _emit(self, event: Event) -> None:
        if not self._closed or isinstance(event, SessionError):
            self._events.put_nowait(event)

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)


def _segment_index(data: dict[str, Any]) -> int | None:
    value = data.get("segment_id")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
