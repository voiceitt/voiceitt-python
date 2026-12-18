"""Recognition options sent to the server with ``set_options``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class RecognitionOptions:
    """Options for a recognition connection.

    ``None`` leaves the server default in place. Every field can be changed while connected.

    Attributes:
        run_itn: Inverse text normalization ("one hundred twenty one" → "121").
        run_capitalization: Capitalize the output.
        run_spoken_command_conversion: Convert spoken punctuation ("comma" → ",").
        filter_profanities: Mask profanities.
        streaming_vad_min_silence_length: Seconds of silence that close a speech segment. Longer
            values suit speakers with long pauses, at the cost of later finals.
        save_audio: Let Voiceitt store the streamed audio. Off unless explicitly enabled. Turn it
            on only if your users consented and your data agreement allows it.
        recognition_mode: Recognition mode. ``"dictation"`` matches the official JavaScript SDK.
    """

    run_itn: bool | None = None
    run_capitalization: bool | None = None
    run_spoken_command_conversion: bool | None = None
    filter_profanities: bool | None = None
    streaming_vad_min_silence_length: float | None = None
    save_audio: bool = False
    recognition_mode: str | None = "dictation"

    def __post_init__(self) -> None:
        silence = self.streaming_vad_min_silence_length
        if silence is not None and silence <= 0:
            raise ValueError("streaming_vad_min_silence_length must be positive")

    def to_payload(self) -> dict[str, Any]:
        """Payload for the ``set_options`` event. Unset options are left out."""
        return {key: value for key, value in asdict(self).items() if value is not None}

    def with_changes(self, **changes: Any) -> RecognitionOptions:
        """Return a copy with the given fields replaced."""
        return replace(self, **changes)
