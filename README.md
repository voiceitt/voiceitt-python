# voiceitt

Python SDK for the [Voiceitt Speech API](https://voiceitt-si-api.readme.io/): real-time
speech-to-text built for people with atypical speech (dysarthria, ALS, cerebral palsy,
Parkinson's, stroke, and more).

This package implements the streaming protocol (Socket.IO), authentication, and connection
lifecycle. The [Pipecat](https://github.com/voiceitt/pipecat-voiceitt) and
[LiveKit Agents](https://github.com/voiceitt/livekit-plugins-voiceitt)
integrations are built on it. You can also use it directly.

Maintained by Voiceitt. Turn-detection guide for atypical speech:
[docs/turn-detection-guide.md](https://github.com/voiceitt/voiceitt-python/blob/main/docs/turn-detection-guide.md).

## Install

```bash
pip install voiceitt
```

Python 3.10 or newer.

## Credentials

Register an application at [developer.voiceitt.com](https://developer.voiceitt.com/) to get an
App ID and an API key. Voiceitt reviews new accounts before the keys work, so register before you need them. Then set:

```bash
export VOICEITT_APP_ID=...
export VOICEITT_API_KEY=...
```

Keep the API key on your server. Never ship it in a browser or mobile app.

## Quick start

```python
import asyncio

from voiceitt import Final, Interim, RecognitionSession


async def main(audio_chunks):
    session = RecognitionSession()  # reads VOICEITT_APP_ID / VOICEITT_API_KEY
    await session.start()  # connect early: loading the model takes a few seconds

    async def print_results():
        async for event in session.events():
            if isinstance(event, Interim):
                print("...", event.text)
            elif isinstance(event, Final):
                print(">>>", event.text)

    printer = asyncio.create_task(print_results())
    for chunk in audio_chunks:  # mono, 16 kHz, little-endian int16 PCM
        await session.send_audio(chunk)
    await session.send_audio(bytes(32000))  # 1 s of silence closes the last segment
    await asyncio.sleep(2)
    await session.aclose()
    await printer
```

## Audio

Mono PCM at 16 kHz only. `send_audio` accepts `int16` PCM, averages multi-channel audio to mono,
and sends it in 200 ms chunks. Resample other rates (for example 8 kHz telephony audio) before
calling it; the Pipecat and LiveKit integrations do this for you.

## Events

The server splits the audio into speech segments with its own voice activity detection. For each
segment you get, in order:

| Event | Meaning |
|---|---|
| `SpeechStarted` | A segment started. |
| `Interim` | Interim text of the segment so far (`stable_text` + `unstable_text`). Replaces the previous interim. |
| `SpeechEnded` | The server detected the end of speech. The final usually follows. |
| `Final` | Final text of the segment. Replaces all its interims. Not sent for segments without speech. |
| `SegmentClosed` | The segment is finished, with or without a final. Every `SpeechStarted` gets one, also when its connection is lost. |

Plus `Ready` (a connection can stream), `Usage` (audio seconds sent), `Reconnecting`, and
`SessionError` (`fatal=True` means the session stopped).

A segment ends after `streaming_vad_min_silence_length` seconds of silence. A segment end is not
necessarily the end of the speaker's turn.

## Options

```python
from voiceitt import RecognitionOptions, RecognitionSession

session = RecognitionSession(
    options=RecognitionOptions(
        streaming_vad_min_silence_length=1.2,  # wait longer before closing a segment
        run_itn=True,  # "one hundred twenty one" -> "121"
        run_spoken_command_conversion=True,  # "comma" -> ","
    )
)
await session.update_options(streaming_vad_min_silence_length=1.5)  # while connected
```

`save_audio` is **off** by default. Set `save_audio=True` only if your users consented and your
data agreement with Voiceitt allows Voiceitt to store their audio.

## Connections, capacity, and errors

- A session holds one model slot on the recognition server from `start()` to `aclose()`, whether
  or not audio is flowing. Always call `aclose()`: it tells the server to free the slot at once.
- When the server is full, connecting fails with `ErrorReason.CAPACITY_EXCEEDED`. When your account
  reached its concurrent stream limit, you get `ErrorReason.RATE_LIMITED`. Both are retried with
  exponential backoff and jitter, then reported as `ErrorReason.GAVE_UP`.
- Lost connections are re-opened automatically. Audio sent meanwhile is buffered (10 s by default)
  and replayed.
- When a server instance announces a shutdown, the session opens a new connection first, moves the
  audio to it, and closes the old one after its last result.
- Tokens are refreshed before they expire and pushed to the live connection.
- Errors a retry cannot fix (for example `NO_CREDITS`, `ACCESS_DENIED`, `INVALID_CREDENTIALS`) end
  the session with a fatal `SessionError`, or raise from `start()`.

Tune this with `SessionConfig`.

## Testing your integration

`voiceitt.testing.FakeVoiceittServer` runs a local fake of the API (HTTP auth and Socket.IO). It
records what your code sends and lets your test emit any server event:

```python
from voiceitt import RecognitionSession, SessionConfig
from voiceitt.testing import FakeVoiceittServer


async def test_final():
    async with FakeVoiceittServer() as server:
        session = RecognitionSession(
            token_provider=server.token_provider(),
            config=SessionConfig(socket_url=server.socket_url),
        )
        await session.start()
        await server.emit(server.last, "recognition", {"text": "hello", "segment_id": 0})
        ...
```

## Development

```bash
uv sync
uv run ruff check && uv run ruff format --check
uv run mypy src
uv run pytest
```

## License

Apache-2.0
