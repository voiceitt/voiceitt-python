"""One Socket.IO connection to the Voiceitt recognition server.

A connection is opened, becomes ready (the server reports both ``connection_ready`` and
``model_ready``, in either order), streams audio, and is closed. It never reconnects by itself:
:class:`~voiceitt.RecognitionSession` decides when to open a new one.

Every connection holds a model slot on the server while it is open. :meth:`VoiceittConnection.close`
sends ``disconnect_request`` first, because a plain disconnect leaves the server-side session (and
its slot) alive for several minutes in case the client comes back.

Each connection has its own cookie jar. The load balancer pins a client to an instance with an
``AWSALB`` cookie; a new connection starting from an empty jar is free to land on another instance,
which is what ``reset_alb_cookies``, ``pre_shutdown`` and ``critical_error`` ask for.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import aiohttp
import socketio

from ._constants import CONNECT_TIMEOUT_S, READY_TIMEOUT_S, SOCKET_URL, SOCKETIO_PATH
from .audio import AUDIO_TYPE
from .errors import ErrorReason, VoiceittError, error_from_payload

logger = logging.getLogger("voiceitt.connection")

ConnectionEventHandler = Callable[[int, str, Any], None]
"""Receives ``(connection_id, event_name, payload)`` for server events after the connection opened.

Event names are the server's (``partial_recognition``, ``recognition``, ``start_of_speech``,
``end_of_speech``, ``error``, ``pre_shutdown``, ``shutdown``, ``reset_alb_cookies``,
``critical_error``) plus ``disconnect`` when the server or network closed the connection.
"""

_FORWARDED_EVENTS = (
    "partial_recognition",
    "recognition",
    "start_of_speech",
    "end_of_speech",
    "pre_shutdown",
    "shutdown",
    "reset_alb_cookies",
)
_DISCONNECT_REQUEST_WAIT_S = 1.0


@dataclass(frozen=True)
class ConnectionSettings:
    """Where and how to connect.

    Attributes:
        socket_url: Base URL of the recognition server.
        socketio_path: Socket.IO path on that server.
        connect_timeout: Seconds allowed for the Socket.IO handshake.
        ready_timeout: Seconds allowed from handshake to ready (model loaded).
    """

    socket_url: str = SOCKET_URL
    socketio_path: str = SOCKETIO_PATH
    connect_timeout: float = CONNECT_TIMEOUT_S
    ready_timeout: float = READY_TIMEOUT_S


class VoiceittConnection:
    """A single recognition socket.

    Args:
        connection_id: Sequence number, unique within a session.
        settings: Endpoint and timeouts.
        on_event: Called synchronously, in arrival order, for every server event once open.
    """

    def __init__(
        self,
        connection_id: int,
        settings: ConnectionSettings,
        on_event: ConnectionEventHandler,
    ) -> None:
        self.id = connection_id
        self._settings = settings
        self._on_event = on_event
        self._http: aiohttp.ClientSession | None = None
        self._sio: Any = None
        self._connect_error: object = None
        self._connection_ready = False
        self._model_ready = False
        self._ready: asyncio.Future[None] | None = None
        self._is_open = False
        self._closing = False
        self._disconnected = asyncio.Event()

    @property
    def is_open(self) -> bool:
        """Whether the connection is ready and can carry audio."""
        return self._is_open and not self._closing and bool(self._sio and self._sio.connected)

    async def open(self, token: str, refresh_token: str, options: dict[str, Any]) -> float:
        """Connect, send recognition options, and wait until the server is ready.

        Args:
            token: JWT for the handshake.
            refresh_token: Refresh token, passed along as the JavaScript SDK does.
            options: ``set_options`` payload, sent before any audio.

        Returns:
            Seconds from the start of the call to ready.

        Raises:
            VoiceittError: Classified failure. The connection is closed when this is raised.
        """
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._http = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))
        self._sio = socketio.AsyncClient(
            reconnection=False, http_session=self._http, handle_sigint=False
        )
        self._register_handlers()
        try:
            await self._handshake(token, refresh_token)
            await self._sio.emit("set_options", options)
            await asyncio.wait_for(asyncio.shield(self._ready), self._settings.ready_timeout)
        except asyncio.TimeoutError:
            await self._abort()
            raise VoiceittError(
                ErrorReason.READY_TIMEOUT, "Connection did not become ready in time"
            ) from None
        except VoiceittError:
            await self._abort()
            raise
        except Exception as exc:
            await self._abort()
            raise VoiceittError(
                ErrorReason.CONNECT_ERROR, f"Connection failed ({type(exc).__name__})"
            ) from None
        self._is_open = True
        return time.monotonic() - started

    async def send_audio(self, pcm: bytes) -> None:
        """Send one chunk of mono 16 kHz ``int16`` PCM.

        Raises:
            VoiceittError: With reason ``DISCONNECTED`` if the connection cannot carry audio.
        """
        if not self.is_open:
            raise VoiceittError(ErrorReason.DISCONNECTED, "Connection is not open")
        try:
            await self._sio.emit("stream_audio_samples", (pcm, AUDIO_TYPE))
        except Exception as exc:
            raise VoiceittError(
                ErrorReason.DISCONNECTED, f"Failed to send audio ({type(exc).__name__})"
            ) from None

    async def stop_stream_processing(self) -> None:
        """End the server's current stream; the next audio chunk starts a new one.

        This is not a "finalize": the server closes an open speech segment with
        ``end_of_speech`` but sends **no** ``recognition`` for it, so its text is lost
        (observed against production, December 2026). Only call it while no segment is open.
        """
        await self._emit_quietly("stop_stream_processing")

    async def set_options(self, options: dict[str, Any]) -> None:
        """Send ``set_options``. Errors come back as ``error`` events."""
        await self._emit_quietly("set_options", options)

    async def refresh_token(self, token: str) -> None:
        """Hand a renewed JWT to the server before the current one expires."""
        await self._emit_quietly("refresh_token", {"token": token})

    async def close(self, *, release_session: bool = True) -> None:
        """Close the connection. Idempotent.

        Args:
            release_session: Send ``disconnect_request`` first so the server frees the model slot
                at once instead of keeping the session for a possible reconnect.
        """
        if self._closing:
            await self._disconnected.wait()
            return
        self._closing = True
        self._is_open = False
        sio = self._sio
        try:
            if sio is not None and sio.connected:
                if release_session:
                    try:
                        await sio.emit("disconnect_request")
                        # The server drops the socket itself shortly after; give it the chance
                        # so the request is not cut off by our own disconnect.
                        await asyncio.wait_for(
                            self._disconnected.wait(), _DISCONNECT_REQUEST_WAIT_S
                        )
                    except asyncio.TimeoutError:
                        pass
                    except Exception as exc:
                        logger.debug("disconnect_request failed", exc_info=exc)
                await sio.disconnect()
        finally:
            if self._http is not None:
                await self._http.close()
            self._settle_ready(VoiceittError(ErrorReason.CLOSED, "Connection closed"))
            self._disconnected.set()

    async def _abort(self) -> None:
        await self.close(release_session=True)

    async def _handshake(self, token: str, refresh_token: str) -> None:
        url = self._settings.socket_url
        timeout = self._settings.connect_timeout
        try:
            await asyncio.wait_for(
                self._sio.connect(
                    url,
                    auth={"token": token, "refresh_token": refresh_token},
                    transports=["websocket"],
                    socketio_path=self._settings.socketio_path,
                    # The server signs the session in and picks a model before it accepts the
                    # namespace; the library default of 1 s is too short for that.
                    wait_timeout=timeout,
                ),
                timeout + 1.0,
            )
        except asyncio.TimeoutError:
            raise VoiceittError(ErrorReason.CONNECT_TIMEOUT, "Connection timed out") from None
        except socketio.exceptions.ConnectionError:
            raise error_from_payload(
                self._connect_error, fallback=ErrorReason.CONNECT_ERROR
            ) from None
        if not self._sio.connected:
            raise error_from_payload(self._connect_error, fallback=ErrorReason.CONNECT_ERROR)

    def _register_handlers(self) -> None:
        sio = self._sio

        async def on_connect_error(data: object = None) -> None:
            self._connect_error = data

        async def on_disconnect(*_: object) -> None:
            was_open = self._is_open
            self._is_open = False
            self._disconnected.set()
            self._settle_ready(VoiceittError(ErrorReason.DISCONNECTED, "Connection closed"))
            if was_open and not self._closing:
                self._on_event(self.id, "disconnect", None)

        async def on_connection_ready(*_: object) -> None:
            self._connection_ready = True
            self._check_ready()

        async def on_model_ready(*_: object) -> None:
            self._model_ready = True
            self._check_ready()

        async def on_model_loading(*_: object) -> None:
            self._model_ready = False

        async def on_model_missing(*_: object) -> None:
            self._settle_ready(
                VoiceittError(ErrorReason.MODEL_MISSING, "Recognition model missing")
            )

        async def on_model_loading_error(*_: object) -> None:
            self._settle_ready(
                VoiceittError(ErrorReason.MODEL_LOADING_ERROR, "Recognition model failed to load")
            )

        async def on_critical_error(*_: object) -> None:
            error = VoiceittError(ErrorReason.SERVER_ERROR, "Recognition server critical error")
            if not self._settle_ready(error):
                self._on_event(self.id, "critical_error", None)

        async def on_error(data: object = None) -> None:
            if not self._settle_ready(error_from_payload(data)):
                self._on_event(self.id, "error", data)

        sio.on("connect_error", on_connect_error)
        sio.on("disconnect", on_disconnect)
        sio.on("connection_ready", on_connection_ready)
        sio.on("model_ready", on_model_ready)
        sio.on("model_loading", on_model_loading)
        sio.on("model_missing", on_model_missing)
        sio.on("model_loading_error", on_model_loading_error)
        sio.on("critical_error", on_critical_error)
        sio.on("error", on_error)
        for name in _FORWARDED_EVENTS:
            sio.on(name, self._forwarder(name))

    def _forwarder(self, name: str) -> Callable[..., Any]:
        async def forward(data: object = None, *_: object) -> None:
            self._on_event(self.id, name, data)

        return forward

    def _check_ready(self) -> None:
        if self._connection_ready and self._model_ready:
            self._settle_ready(None)

    def _settle_ready(self, error: VoiceittError | None) -> bool:
        """Resolve the pending open. Returns False when it was already settled."""
        ready = self._ready
        if ready is None or ready.done():
            return False
        if error is None:
            ready.set_result(None)
        else:
            ready.set_exception(error)
            # Nobody may await it any more (open() already gave up); avoid a warning.
            ready.exception()
        return True

    async def _emit_quietly(self, event: str, *args: object) -> None:
        if self._sio is None or not self._sio.connected or self._closing:
            return
        try:
            data = args[0] if len(args) == 1 else (tuple(args) if args else None)
            await self._sio.emit(event, data)
        except Exception as exc:
            logger.debug("emit failed", extra={"event": event}, exc_info=exc)
