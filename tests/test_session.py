from __future__ import annotations

import asyncio
import struct

import pytest

from voiceitt import (
    AppCredentials,
    ErrorReason,
    Final,
    Interim,
    LatencySample,
    MetricsHooks,
    Ready,
    Reconnecting,
    SegmentClosed,
    SegmentId,
    SessionError,
    SpeechEnded,
    SpeechStarted,
    TokenProvider,
    Usage,
    VoiceittError,
)
from voiceitt.testing import FakeVoiceittServer, ScriptStep

from .conftest import EventCollector, SessionFactory, pcm_silence

# --- connecting -----------------------------------------------------------------------------


async def test_start_waits_for_ready_and_sends_options_first(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    assert session.is_ready
    client = server.last
    assert client.auth["token"].startswith("token-")
    assert client.received[0] == "set_options"
    assert client.options[0] == {"save_audio": False, "recognition_mode": "dictation"}
    await collector.wait_for(lambda: bool(collector.of(Ready)))


async def test_ready_needs_both_signals_in_any_order(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.ready_events = ("connection_ready", "model_loading", "model_ready")
    session = make_session()
    await session.start()
    assert session.is_ready


async def test_never_ready_times_out_without_retry(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.ready_events = ("connection_ready", "model_loading")
    session = make_session(config={"ready_timeout": 0.3})
    with pytest.raises(VoiceittError) as info:
        await session.start()
    assert info.value.reason is ErrorReason.READY_TIMEOUT
    assert len(server.clients) == 1
    await server.wait_for(lambda: not server.last.connected)


async def test_model_missing_is_fatal(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.ready_events = ("model_missing",)
    with pytest.raises(VoiceittError) as info:
        await make_session().start()
    assert info.value.reason is ErrorReason.MODEL_MISSING


async def test_capacity_refusal_is_retried(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.refuse_connections.extend(["Capacity exceeded", "Capacity exceeded"])
    session = make_session()
    await session.start()
    assert session.is_ready
    assert not server.refuse_connections


async def test_gives_up_after_retry_budget(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.refuse_connections.extend(["Capacity exceeded"] * 10)
    with pytest.raises(VoiceittError) as info:
        await make_session().start()
    assert info.value.reason is ErrorReason.GAVE_UP
    assert info.value.root_reason is ErrorReason.CAPACITY_EXCEEDED
    assert info.value.code is None
    assert "Capacity exceeded" in info.value.message
    assert len(server.refuse_connections) == 10 - 4  # first try + 3 retries


async def test_refused_token_is_refreshed_once(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    provider = server.token_provider()
    await provider.get_tokens()
    server.revoke_tokens()
    session = make_session(token_provider=provider)
    await session.start()
    assert session.is_ready
    assert server.refreshes == 1
    await provider.aclose()


async def test_invalid_credentials_fail_fast(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    provider = TokenProvider(AppCredentials(server.app_id, "wrong-key"), api_url=server.url)
    with pytest.raises(VoiceittError) as info:
        await make_session(token_provider=provider).start()
    assert info.value.reason is ErrorReason.INVALID_CREDENTIALS
    assert server.clients == []
    await provider.aclose()


# --- streaming and results ------------------------------------------------------------------


async def test_audio_is_sent_as_int16_chunks_of_200ms(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    await session.start()
    audio = struct.pack("<4800h", *range(4800))  # 300 ms
    await session.send_audio(audio)
    await server.wait_for(lambda: server.last.audio_seconds >= 0.2)
    assert server.last.audio_types == ["int16"]
    assert bytes(server.last.audio) == audio[: 3200 * 2]


async def test_stereo_is_downmixed(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    await session.start()
    await session.send_audio(struct.pack("<2h", 100, 300) * 3200, channels=2)
    await server.wait_for(lambda: server.last.audio_seconds >= 0.2)
    assert bytes(server.last.audio) == struct.pack("<h", 200) * 3200


async def test_rejects_other_sample_rates(make_session: SessionFactory) -> None:
    session = make_session()
    with pytest.raises(ValueError, match="16000"):
        await session.send_audio(b"\x00\x00", sample_rate=8000)


async def test_segment_events_in_order(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    client = server.last
    await server.emit(client, "start_of_speech", {"segment_id": 0})
    await server.emit(
        client, "partial_recognition", {"text": "HELLO", "unstable_text": "WORLD", "segment_id": 0}
    )
    await server.emit(
        client, "partial_recognition", {"text": "WORLD I", "unstable_text": "", "segment_id": 0}
    )
    await server.emit(client, "end_of_speech", {"segment_id": 0})
    await server.emit(
        client,
        "recognition",
        {"text": "Hello world, I.", "segment_id": 0, "start_time": 0.4, "end_time": 1.9},
    )
    await collector.wait_for(lambda: bool(collector.of(SegmentClosed)))
    kinds = [type(e) for e in collector.events if not isinstance(e, Ready)]
    assert kinds == [SpeechStarted, Interim, Interim, SpeechEnded, Final, SegmentClosed]
    interims = collector.of(Interim)
    assert interims[0].text == "HELLO WORLD"
    assert interims[1].text == "HELLO WORLD I"
    assert interims[1].unstable_text == ""
    final = collector.of(Final)[0]
    assert final.segment == SegmentId(client_connection_id(collector), 0)
    assert (final.text, final.start_time, final.end_time) == ("Hello world, I.", 0.4, 1.9)
    assert final.stream_offset == 0.0


def client_connection_id(collector: EventCollector) -> int:
    return int(collector.of(Ready)[-1].connection)


async def test_speech_started_is_synthesised_from_first_partial(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(
        server.last, "partial_recognition", {"text": "", "unstable_text": "HI", "segment_id": 3}
    )
    await server.emit(server.last, "recognition", {"text": "Hi.", "segment_id": 3})
    await collector.wait_for(lambda: bool(collector.of(Final)))
    assert len(collector.of(SpeechStarted)) == 1
    assert collector.of(Final)[0].start_time is None


async def test_empty_final_is_dropped(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(server.last, "recognition", {"text": None, "segment_id": 1})
    await server.emit(server.last, "recognition", {"text": "ok", "segment_id": 2})
    await collector.wait_for(lambda: bool(collector.of(Final)))
    assert [f.text for f in collector.of(Final)] == ["ok"]


async def test_segment_without_speech_is_closed_without_a_final(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(server.last, "start_of_speech", {"segment_id": 0})
    await server.emit(server.last, "end_of_speech", {"segment_id": 0})
    await server.emit(server.last, "recognition", {"text": "", "segment_id": 0})
    await collector.wait_for(lambda: bool(collector.of(SegmentClosed)))
    assert not collector.of(Final)
    assert collector.of(SegmentClosed)[0].segment.index == 0


async def test_open_segment_is_closed_when_its_connection_is_lost(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(server.last, "start_of_speech", {"segment_id": 4})
    await collector.wait_for(lambda: bool(collector.of(SpeechStarted)))
    await server.disconnect(server.last)
    await collector.wait_for(lambda: bool(collector.of(SegmentClosed)))
    assert collector.of(SegmentClosed)[0].segment == collector.of(SpeechStarted)[0].segment


async def test_scripted_results_and_usage(make_session: SessionFactory) -> None:
    async with FakeVoiceittServer(
        script=[
            ScriptStep(
                0.2, "partial_recognition", {"text": "", "unstable_text": "A", "segment_id": 0}
            ),
            ScriptStep(0.4, "recognition", {"text": "A.", "segment_id": 0}),
        ]
    ) as scripted:
        session = make_session(
            token_provider=scripted.token_provider(),
            config={"socket_url": scripted.socket_url, "usage_interval_seconds": 0.4},
        )
        collector = EventCollector(session)
        await session.start()
        await session.send_audio(pcm_silence(0.4))
        await collector.wait_for(lambda: bool(collector.of(Final)))
        assert collector.of(Final)[0].text == "A."
        assert sum(u.audio_seconds for u in collector.of(Usage)) == pytest.approx(0.4)
        await session.aclose()


# --- options --------------------------------------------------------------------------------


async def test_update_options_mid_connection(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    await session.start()
    await session.update_options(streaming_vad_min_silence_length=1.5)
    await server.wait_for(lambda: len(server.last.options) == 2)
    assert server.last.options[1]["streaming_vad_min_silence_length"] == 1.5
    assert server.last.options[1]["save_audio"] is False


async def test_locked_options_are_applied_when_no_segment_is_open(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    await session.start()
    server.set_options_errors.append({"code": 1012, "message": "x", "message_dev": "locked"})
    await session.update_options(run_itn=True)
    await server.wait_for(lambda: len(server.last.options) == 3)
    assert server.last.received[-2:] == ["stop_stream_processing", "set_options"]
    assert server.last.options[2]["run_itn"] is True


async def test_locked_options_wait_for_the_open_segment_to_close(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    # Ending the stream mid-segment drops that segment's text, so the stream is ended only
    # after the segment's final transcript.
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    client = server.last
    await server.emit(client, "start_of_speech", {"segment_id": 0})
    await collector.wait_for(lambda: bool(collector.of(SpeechStarted)))
    server.set_options_errors.append({"code": 1012, "message": "x", "message_dev": "locked"})
    await session.update_options(run_itn=True)
    await server.wait_for(lambda: len(client.options) == 2)
    await asyncio.sleep(0.05)
    assert "stop_stream_processing" not in client.received
    await server.emit(client, "recognition", {"text": "Kept.", "segment_id": 0})
    await server.wait_for(lambda: len(client.options) == 3)
    assert client.received[-2:] == ["stop_stream_processing", "set_options"]
    assert collector.of(Final)[0].text == "Kept."


async def test_save_audio_opt_in_is_sent(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    from voiceitt import RecognitionOptions

    session = make_session(options=RecognitionOptions(save_audio=True))
    await session.start()
    assert server.last.options[0]["save_audio"] is True


# --- errors mid-stream ----------------------------------------------------------------------


async def test_fatal_server_error_ends_the_session(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(server.last, "error", {"code": 1017, "message": "No credits left"})
    await collector.done()
    errors = collector.of(SessionError)
    assert errors[-1].fatal and errors[-1].error.reason is ErrorReason.NO_CREDITS
    await server.wait_for(lambda: "disconnect_request" in server.last.received)


async def test_retryable_server_error_is_reported_not_fatal(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.emit(server.last, "error", {"code": 1016, "message": "Internal server error"})
    await collector.wait_for(lambda: bool(collector.of(SessionError)))
    assert not collector.of(SessionError)[0].fatal
    assert session.is_ready


# --- reconnect ------------------------------------------------------------------------------


async def test_dropped_connection_reconnects_and_replays_buffered_audio(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    first = server.last
    await session.send_audio(pcm_silence(0.2))
    await server.wait_for(lambda: first.audio_seconds >= 0.2)
    await server.disconnect(first)
    await collector.wait_for(lambda: bool(collector.of(Reconnecting)))
    await session.send_audio(pcm_silence(0.4))  # sent while reconnecting: buffered
    await collector.wait_for(lambda: len(collector.of(Ready)) == 2)
    second = server.last
    assert second is not first
    await server.wait_for(lambda: second.audio_seconds >= 0.4)
    assert second.received[0] == "set_options"
    await server.emit(second, "recognition", {"text": "again", "segment_id": 0})
    await collector.wait_for(lambda: bool(collector.of(Final)))
    final = collector.of(Final)[0]
    assert final.segment.connection == collector.of(Ready)[1].connection
    assert final.stream_offset == pytest.approx(0.2)


async def test_shutdown_triggers_reconnect(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await server.shutdown(server.last)
    await collector.wait_for(lambda: len(collector.of(Ready)) == 2)
    assert session.is_ready


async def test_reconnect_failure_is_fatal(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    server.refuse_connections.extend(["Capacity exceeded"] * 10)
    await server.disconnect(server.last)
    await collector.done()
    final_error = collector.of(SessionError)[-1]
    assert final_error.fatal and final_error.error.reason is ErrorReason.GAVE_UP


async def test_pre_shutdown_moves_before_closing_the_old_connection(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    old = server.last
    await server.emit(old, "start_of_speech", {"segment_id": 5})
    await server.pre_shutdown(old, grace=30)
    await collector.wait_for(lambda: len(collector.of(Ready)) == 2)
    new = server.last
    assert new is not old
    # The old connection gets silence, so the server closes the open segment itself (a stream
    # stop would drop its text), and is kept until that segment is final.
    await server.wait_for(lambda: old.audio_seconds >= 1.0)
    assert "stop_stream_processing" not in old.received
    assert bytes(old.audio) == bytes(len(old.audio))
    assert old.connected
    await session.send_audio(pcm_silence(0.2))
    await server.wait_for(lambda: new.audio_seconds >= 0.2)
    await server.emit(old, "recognition", {"text": "last words", "segment_id": 5})
    await server.wait_for(lambda: "disconnect_request" in old.received)
    await collector.wait_for(lambda: bool(collector.of(Final)))
    assert collector.of(Final)[0].text == "last words"
    assert old.received.count("disconnect_request") == 1


# --- tokens, close, metrics -----------------------------------------------------------------


async def test_renewed_token_is_pushed_to_the_socket(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    provider = server.token_provider()
    session = make_session(token_provider=provider)
    await session.start()
    tokens = await provider.force_refresh()
    await server.wait_for(lambda: server.last.tokens == [tokens.token])
    await provider.aclose()


async def test_close_releases_the_server_session_and_is_idempotent(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    session = make_session()
    collector = EventCollector(session)
    await session.start()
    await session.aclose()
    await session.aclose()
    await collector.done()
    assert server.last.received.count("disconnect_request") == 1
    await server.wait_for(lambda: not server.last.connected)
    await session.send_audio(pcm_silence(0.2))  # ignored after close
    with pytest.raises(VoiceittError):
        await session.start()


async def test_latency_hooks(server: FakeVoiceittServer, make_session: SessionFactory) -> None:
    samples: list[LatencySample] = []
    session = make_session(metrics=MetricsHooks(on_latency=samples.append))
    collector = EventCollector(session)
    await session.start()
    session.mark_speech_started()
    await asyncio.sleep(0.05)
    await server.emit(
        server.last, "partial_recognition", {"text": "A", "unstable_text": "", "segment_id": 0}
    )
    await collector.wait_for(lambda: bool(collector.of(Interim)))
    session.mark_speech_ended()
    await asyncio.sleep(0.05)
    await server.emit(server.last, "recognition", {"text": "A", "segment_id": 0})
    await collector.wait_for(lambda: bool(collector.of(Final)))
    assert [s.kind for s in samples] == ["first_interim", "final_after_speech_end"]
    assert all(s.seconds >= 0.05 for s in samples)


async def test_options_changed_while_connecting_reach_the_server(
    server: FakeVoiceittServer, make_session: SessionFactory
) -> None:
    server.ready_delay = 0.2
    session = make_session()
    starting = asyncio.create_task(session.start())
    await server.wait_for(lambda: bool(server.clients) and len(server.last.options) == 1)
    await session.update_options(run_itn=True)
    await starting
    await server.wait_for(lambda: len(server.last.options) == 2)
    assert server.last.options[1]["run_itn"] is True
