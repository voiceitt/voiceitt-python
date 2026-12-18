import random
import struct

import pytest

from voiceitt import (
    ErrorReason,
    RecognitionOptions,
    ReconnectPolicy,
    VoiceittError,
    error_from_payload,
)
from voiceitt._transcript import SegmentAssembler, join_words
from voiceitt.audio import CHUNK_SAMPLES, PcmChunker, downmix_to_mono, pcm_seconds
from voiceitt.auth import AppCredentials, AuthTokens

# --- errors ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "reason", "retryable"),
    [
        (
            {
                "code": 1004,
                "message": "Server capacity exceeded. Please try again in a few minutes",
            },
            ErrorReason.CAPACITY_EXCEEDED,
            True,
        ),
        ({"message": "Capacity exceeded"}, ErrorReason.CAPACITY_EXCEEDED, True),
        ("Capacity exceeded", ErrorReason.CAPACITY_EXCEEDED, True),
        ({"code": 1001, "message": "Failed to log in"}, ErrorReason.AUTH_FAILED, True),
        ({"message": "authentication failed"}, ErrorReason.AUTH_FAILED, True),
        ({"code": 1015, "message": "Service is overloaded"}, ErrorReason.RATE_LIMITED, True),
        ({"code": 1017, "message": "No credits left"}, ErrorReason.NO_CREDITS, False),
        ({"code": 1013}, ErrorReason.CONSENTS_REQUIRED, False),
        ({"code": 1012}, ErrorReason.OPTIONS_LOCKED, False),
        ({"code": 1021}, ErrorReason.SHUTTING_DOWN, True),
        ({"code": 1025}, ErrorReason.ACCESS_DENIED, False),
        ({"code": 1007}, ErrorReason.BAD_REQUEST, False),
        ({"code": 9999, "message": "weird"}, ErrorReason.SERVER_ERROR, True),
        (None, ErrorReason.SERVER_ERROR, True),
    ],
)
def test_error_classification(payload: object, reason: ErrorReason, retryable: bool) -> None:
    error = error_from_payload(payload)
    assert error.reason is reason
    assert error.retryable is retryable


def test_error_prefers_developer_message_and_keeps_code() -> None:
    error = error_from_payload(
        {"code": 1004, "message": "user text", "message_dev": "Capacity exceeded"}
    )
    assert error.code == 1004
    assert error.message == "Capacity exceeded"


def test_bool_is_not_an_error_code() -> None:
    assert error_from_payload({"code": True}).code is None


# --- audio ----------------------------------------------------------------------------------


def _pcm(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def test_downmix_averages_channels() -> None:
    assert downmix_to_mono(_pcm(100, 300, -100, -300), 2) == _pcm(200, -200)


def test_downmix_mono_is_identity() -> None:
    data = _pcm(1, 2, 3)
    assert downmix_to_mono(data, 1) is data


def test_downmix_rejects_partial_frames() -> None:
    with pytest.raises(ValueError):
        downmix_to_mono(_pcm(1, 2, 3), 2)


def test_chunker_emits_200ms_chunks_and_keeps_rest() -> None:
    chunker = PcmChunker()
    chunk_bytes = CHUNK_SAMPLES * 2
    assert chunker.push(b"\x00" * (chunk_bytes - 2)) == []
    chunks = chunker.push(b"\x00" * (chunk_bytes + 4))
    assert [len(c) for c in chunks] == [chunk_bytes, chunk_bytes]
    assert chunker.flush() == b"\x00" * 2
    assert chunker.flush() is None


def test_chunker_rejects_odd_bytes() -> None:
    with pytest.raises(ValueError):
        PcmChunker().push(b"\x00")


def test_pcm_seconds() -> None:
    assert pcm_seconds(b"\x00" * 32000) == pytest.approx(1.0)


# --- transcript -----------------------------------------------------------------------------


def test_partial_text_is_a_delta() -> None:
    # The sequence from the stream_audio_samples reference page.
    assembler = SegmentAssembler()
    assert assembler.partial(23, "HELLO", "WORLD I WANT") == ("HELLO", "WORLD I WANT")
    assert assembler.partial(23, "WORLD I", "WANTED TWO AT") == ("HELLO WORLD I", "WANTED TWO AT")
    assert assembler.partial(23, "WANTED TO", "AT A QUESTION") == (
        "HELLO WORLD I WANTED TO",
        "AT A QUESTION",
    )
    assert assembler.partial(23, "ASK A QUESTION", "") == (
        "HELLO WORLD I WANTED TO ASK A QUESTION",
        "",
    )
    assert assembler.partial(24, "HELLO", "AGAIN") == ("HELLO", "AGAIN")
    assembler.close(23)
    assert not assembler.has_text(23)
    assert assembler.has_text(24)


def test_join_words() -> None:
    assert join_words("", " a ") == "a"
    assert join_words("a", "") == "a"
    assert join_words("a ", " b") == "a b"


# --- options --------------------------------------------------------------------------------


def test_options_default_disable_audio_storage() -> None:
    payload = RecognitionOptions().to_payload()
    assert payload == {"save_audio": False, "recognition_mode": "dictation"}


def test_options_payload_includes_set_fields_only() -> None:
    options = RecognitionOptions(streaming_vad_min_silence_length=1.5, run_itn=True)
    assert options.to_payload() == {
        "run_itn": True,
        "streaming_vad_min_silence_length": 1.5,
        "save_audio": False,
        "recognition_mode": "dictation",
    }


def test_options_reject_non_positive_silence() -> None:
    with pytest.raises(ValueError):
        RecognitionOptions(streaming_vad_min_silence_length=0)


# --- reconnect policy -----------------------------------------------------------------------


def test_backoff_grows_with_half_jitter_and_caps() -> None:
    random.seed(1)
    policy = ReconnectPolicy(base_delay=2.0, max_delay=60.0, max_attempts=6)
    for attempt in range(8):
        full = min(2.0 * 2**attempt, 60.0)
        delay = policy.delay(attempt)
        assert full * 0.5 <= delay <= full


# --- credentials and tokens -----------------------------------------------------------------


def test_credentials_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICEITT_APP_ID", "app")
    monkeypatch.setenv("VOICEITT_API_KEY", "secret-value")
    monkeypatch.delenv("VOICEITT_USER_ID", raising=False)
    credentials = AppCredentials.from_env()
    assert credentials == AppCredentials("app", "secret-value")
    assert "secret-value" not in repr(credentials)


def test_credentials_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICEITT_APP_ID", raising=False)
    monkeypatch.delenv("VOICEITT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VOICEITT_APP_ID"):
        AppCredentials.from_env()


def test_user_id_length_limit() -> None:
    with pytest.raises(ValueError):
        AppCredentials("a", "b", user_id="x" * 37)


def test_tokens_parse_milliseconds() -> None:
    tokens = AuthTokens.from_response(
        {
            "token": "t",
            "token_expires_at": 2_000_000,
            "refresh_token": "r",
            "refresh_token_expires_at": 3_000_000,
        }
    )
    assert tokens.expires_at == 2000.0
    assert tokens.refresh_expires_at == 3000.0
    assert "t" not in repr(tokens).replace("AuthTokens", "").replace("expires_at", "")


def test_tokens_default_lifetime() -> None:
    tokens = AuthTokens.from_response({"token": "t", "refresh_token": "r"}, now=100.0)
    assert tokens.expires_at == 100.0 + 3600


def test_hint_follows_the_root_reason() -> None:
    cause = VoiceittError(ErrorReason.CAPACITY_EXCEEDED, "Capacity exceeded")
    try:
        raise VoiceittError(ErrorReason.GAVE_UP, "gave up") from cause
    except VoiceittError as error:
        assert error.hint is not None and "capacity" in error.hint
    assert VoiceittError(ErrorReason.BAD_REQUEST, "x").hint is None
