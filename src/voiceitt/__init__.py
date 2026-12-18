"""Python SDK for the Voiceitt Speech API.

Real-time speech-to-text for people with atypical speech, over the Voiceitt Socket.IO streaming
API. Framework integrations (Pipecat, LiveKit Agents) build on :class:`RecognitionSession`.
"""

from .auth import AppCredentials, AuthClient, AuthTokens, TokenProvider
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
from .session import (
    LatencySample,
    MetricsHooks,
    RecognitionSession,
    ReconnectPolicy,
    SessionConfig,
)
from .version import __version__

__all__ = [
    "AppCredentials",
    "AuthClient",
    "AuthTokens",
    "ConnectionSettings",
    "ErrorReason",
    "Event",
    "Final",
    "Interim",
    "LatencySample",
    "MetricsHooks",
    "Ready",
    "Reconnecting",
    "ReconnectPolicy",
    "RecognitionOptions",
    "RecognitionSession",
    "SegmentClosed",
    "SegmentId",
    "SessionConfig",
    "SessionError",
    "SpeechEnded",
    "SpeechStarted",
    "TokenProvider",
    "Usage",
    "VoiceittConnection",
    "VoiceittError",
    "__version__",
    "error_from_payload",
]
