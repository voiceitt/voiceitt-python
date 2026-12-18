"""Error model for the Voiceitt Speech API.

Every failure surfaces as a :class:`VoiceittError` with an :class:`ErrorReason`. The reason decides
whether the session retries, so anything a retry cannot fix has a reason of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum


class ErrorReason(str, Enum):
    """Why an operation failed."""

    AUTH_FAILED = "auth_failed"
    """The recognition server refused the token. Retried once after a token refresh."""
    INVALID_CREDENTIALS = "invalid_credentials"
    """The App ID or API key was refused at sign-in."""
    CAPACITY_EXCEEDED = "capacity_exceeded"
    """The recognition server has no free model slot. Retried with backoff."""
    RATE_LIMITED = "rate_limited"
    """The account reached its limit of concurrent streams. Retried with backoff."""
    NO_CREDITS = "no_credits"
    """The account has no credits left."""
    ACCESS_DENIED = "access_denied"
    """The account cannot use the service (not activated, no entitlement, paused, ...)."""
    CONSENTS_REQUIRED = "consents_required"
    """The user has to accept a new privacy policy first."""
    BAD_REQUEST = "bad_request"
    """The client sent something the server cannot process. A bug, not a transient fault."""
    STREAM_CONFLICT = "stream_conflict"
    """Another stream is already active for this connection."""
    OPTIONS_LOCKED = "options_locked"
    """Recognition options cannot change while audio is streaming."""
    SHUTTING_DOWN = "shutting_down"
    """The server instance is shutting down. Reconnect to another instance."""
    MODEL_MISSING = "model_missing"
    """The server has no recognition model for this account."""
    MODEL_LOADING_ERROR = "model_loading_error"
    """The server failed to load the recognition model."""
    READY_TIMEOUT = "ready_timeout"
    """The socket connected but never became ready to stream."""
    CONNECT_TIMEOUT = "connect_timeout"
    """The connection was not established in time."""
    CONNECT_ERROR = "connect_error"
    """The transport failed (network, TLS, refused for an unclassified reason)."""
    DISCONNECTED = "disconnected"
    """The connection dropped while it was in use."""
    SERVER_ERROR = "server_error"
    """Anything else the server reported."""
    GAVE_UP = "gave_up"
    """The reconnect budget ran out."""
    CLOSED = "closed"
    """The session was closed by the caller."""


_RETRYABLE = frozenset(
    {
        ErrorReason.AUTH_FAILED,
        ErrorReason.CAPACITY_EXCEEDED,
        ErrorReason.RATE_LIMITED,
        ErrorReason.SHUTTING_DOWN,
        ErrorReason.MODEL_LOADING_ERROR,
        ErrorReason.CONNECT_TIMEOUT,
        ErrorReason.CONNECT_ERROR,
        ErrorReason.DISCONNECTED,
        ErrorReason.SERVER_ERROR,
    }
)

# Error codes the recognition server sends in `error` event payloads.
_CODE_REASONS: dict[int, ErrorReason] = {
    1001: ErrorReason.AUTH_FAILED,
    1002: ErrorReason.SERVER_ERROR,
    1003: ErrorReason.SERVER_ERROR,
    1004: ErrorReason.CAPACITY_EXCEEDED,
    1005: ErrorReason.BAD_REQUEST,
    1006: ErrorReason.BAD_REQUEST,
    1007: ErrorReason.BAD_REQUEST,
    1008: ErrorReason.SERVER_ERROR,
    1009: ErrorReason.BAD_REQUEST,
    1010: ErrorReason.BAD_REQUEST,
    1011: ErrorReason.STREAM_CONFLICT,
    1012: ErrorReason.OPTIONS_LOCKED,
    1013: ErrorReason.CONSENTS_REQUIRED,
    1014: ErrorReason.SERVER_ERROR,
    1015: ErrorReason.RATE_LIMITED,
    1016: ErrorReason.SERVER_ERROR,
    1017: ErrorReason.NO_CREDITS,
    1018: ErrorReason.BAD_REQUEST,
    1019: ErrorReason.BAD_REQUEST,
    1020: ErrorReason.SERVER_ERROR,
    1021: ErrorReason.SHUTTING_DOWN,
    **dict.fromkeys(range(1022, 1029), ErrorReason.ACCESS_DENIED),
}

_CAPACITY_MESSAGE = "capacity exceeded"
_AUTH_FAILED_MESSAGE = "authentication failed"


_HINTS: dict[ErrorReason, str] = {
    ErrorReason.CAPACITY_EXCEEDED: (
        "Voiceitt has no free recognition capacity right now. Each open session holds one slot "
        "for the whole call. Retry later or contact Voiceitt to raise capacity."
    ),
    ErrorReason.RATE_LIMITED: (
        "Your Voiceitt account reached its limit of concurrent streams. Close idle sessions or "
        "contact Voiceitt to raise the limit."
    ),
    ErrorReason.NO_CREDITS: "Your Voiceitt account has no credits left.",
    ErrorReason.INVALID_CREDENTIALS: "Check VOICEITT_APP_ID and VOICEITT_API_KEY.",
    ErrorReason.ACCESS_DENIED: "Your Voiceitt account has no access to this service.",
    ErrorReason.CONSENTS_REQUIRED: "The Voiceitt user has not accepted the required consents.",
}


class VoiceittError(Exception):
    """A classified failure.

    Attributes:
        reason: Why it failed.
        code: Numeric code from the server payload, when there was one.
        message: Human-readable description.
    """

    def __init__(self, reason: ErrorReason, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.code = code
        self.message = message

    @property
    def retryable(self) -> bool:
        """Whether a new attempt can succeed."""
        return self.reason in _RETRYABLE

    @property
    def root_reason(self) -> ErrorReason:
        """Reason of the last failed attempt when retries gave up; otherwise :attr:`reason`."""
        cause = self.__cause__
        if self.reason is ErrorReason.GAVE_UP and isinstance(cause, VoiceittError):
            return cause.root_reason
        return self.reason

    @property
    def hint(self) -> str | None:
        """What the developer can do about it, for errors they can fix; otherwise ``None``."""
        return _HINTS.get(self.root_reason)

    def __repr__(self) -> str:
        return (
            f"VoiceittError(reason={self.reason.value!r}, code={self.code!r}, "
            f"message={self.message!r})"
        )


def _reason_from_message(message: str) -> ErrorReason | None:
    lowered = message.lower()
    if _CAPACITY_MESSAGE in lowered:
        return ErrorReason.CAPACITY_EXCEEDED
    if _AUTH_FAILED_MESSAGE in lowered:
        return ErrorReason.AUTH_FAILED
    return None


def error_from_payload(
    payload: object, *, fallback: ErrorReason = ErrorReason.SERVER_ERROR
) -> VoiceittError:
    """Classify a server error payload.

    The server sends ``{"code", "message", "message_dev"}`` in `error` events and a bare
    ``{"message"}`` (or a string) when it refuses a connection. The code wins when present;
    the developer message, then the user message, are the fallbacks.

    Args:
        payload: The payload as received.
        fallback: Reason used when nothing in the payload is recognised.

    Returns:
        The classified error.
    """
    if isinstance(payload, VoiceittError):
        return payload

    code: int | None = None
    message_dev = ""
    message = ""
    if isinstance(payload, Mapping):
        raw_code = payload.get("code")
        code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
        message_dev = str(payload.get("message_dev") or "")
        message = str(payload.get("message") or "")
    elif isinstance(payload, str):
        message = payload
    elif payload is not None:
        message = str(payload)

    reason = _CODE_REASONS.get(code) if code is not None else None
    if reason is None:
        reason = _reason_from_message(message_dev) or _reason_from_message(message) or fallback
    text = message_dev or message or reason.value
    return VoiceittError(reason, text, code=code)
