"""Framework-agnostic events produced by a :class:`~voiceitt.RecognitionSession`.

Segment semantics. The server splits the audio stream into speech segments with its own voice
activity detection. For each segment the session emits, in order:

1. :class:`SpeechStarted` once,
2. zero or more :class:`Interim`,
3. :class:`SpeechEnded` when the server reports the end of speech (may be absent),
4. :class:`Final` with the segment's text (absent when the segment held no speech),
5. :class:`SegmentClosed` once, after the server's result for the segment, or when the
   connection carrying the segment is lost.

A segment end is not a turn end: one user turn can span several segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import VoiceittError


@dataclass(frozen=True)
class SegmentId:
    """Identifies a speech segment across reconnects.

    Attributes:
        connection: Sequence number of the connection the segment came from.
        index: The server's ``segment_id`` on that connection.
    """

    connection: int
    index: int


@dataclass(frozen=True)
class Ready:
    """A connection is ready to carry audio."""

    connection: int
    connect_seconds: float
    """Time from starting the connection attempt to ready."""


@dataclass(frozen=True)
class SpeechStarted:
    """The server detected the start of a speech segment."""

    segment: SegmentId


@dataclass(frozen=True)
class Interim:
    """Interim transcript of the current segment. Replaces any earlier interim of the segment."""

    segment: SegmentId
    text: str
    """Full interim text: ``stable_text`` followed by ``unstable_text``."""
    stable_text: str
    """Text the server will not change any more within this segment."""
    unstable_text: str
    """Text that may still change."""


@dataclass(frozen=True)
class SpeechEnded:
    """The server detected the end of a speech segment. Its :class:`Final` usually follows."""

    segment: SegmentId


@dataclass(frozen=True)
class Final:
    """Final transcript of a segment. Replaces all interims of the segment."""

    segment: SegmentId
    text: str
    start_time: float | None
    """Segment start in seconds, relative to the start of the stream on its connection."""
    end_time: float | None
    """Segment end in seconds, relative to the start of the stream on its connection."""
    stream_offset: float
    """Seconds of session audio sent before this connection's stream began.

    ``stream_offset + start_time`` places the segment on the session's audio timeline.
    """


@dataclass(frozen=True)
class SegmentClosed:
    """No more events will come for this segment.

    Follows its :class:`Final`, or stands alone when the segment held no speech or its
    connection was lost. Every :class:`SpeechStarted` is matched by one :class:`SegmentClosed`.
    """

    segment: SegmentId


@dataclass(frozen=True)
class Usage:
    """Audio sent to the server since the previous :class:`Usage` event."""

    audio_seconds: float


@dataclass(frozen=True)
class Reconnecting:
    """The session lost its connection, or was asked to move, and is opening a new one."""

    error: VoiceittError


@dataclass(frozen=True)
class SessionError:
    """An error the caller should know about.

    When ``fatal`` is true the session has stopped and the event stream ends after this event.
    """

    error: VoiceittError
    fatal: bool = field(default=False)


Event = (
    Ready
    | SpeechStarted
    | Interim
    | SpeechEnded
    | Final
    | SegmentClosed
    | Usage
    | Reconnecting
    | SessionError
)
"""Union of all session events."""
