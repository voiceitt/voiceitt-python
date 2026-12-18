"""Audio helpers.

The Voiceitt streaming API accepts mono PCM at 16 kHz only. This module converts what frameworks
deliver (16-bit PCM, possibly multi-channel) into 200 ms mono chunks.

Resampling is deliberately not done here: Pipecat and LiveKit Agents both resample input to the
rate a service asks for, with better resamplers than a small dependency-free one would be. Callers
that are not inside a framework must resample to 16 kHz themselves.
"""

from __future__ import annotations

import sys
from array import array

SAMPLE_RATE = 16000
"""The only sample rate the API accepts."""
CHUNK_SAMPLES = 3200
"""Recommended chunk size: 200 ms at 16 kHz."""
SAMPLE_WIDTH = 2
"""Bytes per ``int16`` sample."""
AUDIO_TYPE = "int16"
"""Sample type string sent with every chunk."""


def _to_array(pcm: bytes) -> array[int]:
    if len(pcm) % SAMPLE_WIDTH:
        raise ValueError("int16 PCM must contain a whole number of samples")
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _to_bytes(samples: array[int]) -> bytes:
    if sys.byteorder == "big":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def downmix_to_mono(pcm: bytes, channels: int) -> bytes:
    """Average interleaved little-endian ``int16`` channels into one.

    Args:
        pcm: Interleaved samples.
        channels: Number of channels in ``pcm``.

    Returns:
        Mono ``int16`` PCM. The input is returned unchanged when it is already mono.

    Raises:
        ValueError: If ``channels`` is not positive or ``pcm`` holds a partial frame.
    """
    if channels < 1:
        raise ValueError("channels must be at least 1")
    if channels == 1:
        return pcm
    samples = _to_array(pcm)
    if len(samples) % channels:
        raise ValueError("PCM does not contain a whole number of frames")
    mono = array(
        "h",
        (int(sum(samples[i : i + channels]) / channels) for i in range(0, len(samples), channels)),
    )
    return _to_bytes(mono)


def pcm_seconds(pcm: bytes) -> float:
    """Duration of mono 16 kHz ``int16`` PCM, in seconds."""
    return len(pcm) / (SAMPLE_WIDTH * SAMPLE_RATE)


class PcmChunker:
    """Re-packs a stream of mono ``int16`` PCM into fixed-size chunks.

    Args:
        chunk_samples: Samples per output chunk. Defaults to 200 ms at 16 kHz.
    """

    def __init__(self, chunk_samples: int = CHUNK_SAMPLES) -> None:
        if chunk_samples < 1:
            raise ValueError("chunk_samples must be at least 1")
        self._chunk_bytes = chunk_samples * SAMPLE_WIDTH
        self._buffer = bytearray()

    def push(self, pcm: bytes) -> list[bytes]:
        """Add audio and return every complete chunk now available."""
        if len(pcm) % SAMPLE_WIDTH:
            raise ValueError("int16 PCM must contain a whole number of samples")
        self._buffer.extend(pcm)
        chunks: list[bytes] = []
        while len(self._buffer) >= self._chunk_bytes:
            chunks.append(bytes(self._buffer[: self._chunk_bytes]))
            del self._buffer[: self._chunk_bytes]
        return chunks

    def flush(self) -> bytes | None:
        """Return the buffered remainder, if any, and empty the buffer."""
        if not self._buffer:
            return None
        rest = bytes(self._buffer)
        self._buffer.clear()
        return rest
