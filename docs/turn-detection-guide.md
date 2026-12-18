# Turn detection for atypical speech with Voiceitt

Voice agents decide when the user has finished speaking, and then reply. Default settings are
tuned for fluent speech. People with ALS, cerebral palsy, Parkinson's, after a stroke or with
other speech differences often pause mid-sentence, for a second or longer. With default settings
the agent takes the first half of the sentence as the whole turn and replies too early.

This guide gives tested settings for LiveKit Agents and Pipecat with Voiceitt speech-to-text.

## How it works

Voiceitt ends a phrase after `streaming_vad_min_silence_length` seconds of silence and then
sends its final transcript. The frameworks end the user's turn on that signal, on their own
voice activity detection (VAD), or on a turn-detection model.

Two rules from our benchmark:

1. **A pause ends the turn if it is longer than the wait.** No setting can tell a long pause
   from the end of a sentence. Choose the wait from the longest pause your users make.
2. **Each second of wait adds about a second to every reply.** Choose the shortest wait that
   covers your users' pauses.

A longer Voiceitt silence window has a second benefit: Voiceitt recognizes a halting phrase as
one piece, which is more accurate. In our tests, words spoken one by one had 30% word errors
with the 0.75 s default and 10% with 1.25 s or more. So set the wait on the Voiceitt side,
not only in the framework.

## Presets

Pick by the longest pause your users make in the middle of a sentence.

| Preset | Pauses up to | Voiceitt silence window | Typical wait before reply (p50) |
|---|---|---|---|
| Default | short (fluent speech) | 0.75 s | 1.3 s |
| Mild | 1 s, or word-by-word speech | 1.25 s | 1.9 to 2.0 s |
| Moderate | 2 s | 2.0 s | 2.8 to 2.9 s |
| Severe | 3 s | 3.0 s | 3.8 s (p90 5.9 s) |

Choose a window about 0.5 s longer than the longest pause. A pause exactly as long as the window
is borderline: on a real voice, a 3 s pause ended the turn at the 3.0 s window in LiveKit.

The waits are measured from the real end of speech to the end of the turn, on synthetic speech
with inserted pauses and on a few recordings of one real speaker (see the
[benchmark results](../bench/RESULTS.md)). In those tests each
preset held the turn for pauses up to its limit, except the one real 3 s pause above, and ended
most turns early for longer pauses.

### LiveKit Agents

Use `turn_detection="stt"` so Voiceitt's end of speech ends the turn. Keep a VAD in the session
to detect interruptions.

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import silero, voiceitt

PRESETS = {"default": 0.75, "mild": 1.25, "moderate": 2.0, "severe": 3.0}

session = AgentSession(
    stt=voiceitt.STT(streaming_vad_min_silence_length=PRESETS["moderate"]),
    vad=silero.VAD.load(),
    turn_handling=TurnHandlingOptions(turn_detection="stt"),
    llm=...,
    tts=...,
)
```

Leave `endpointing.min_delay` at its default. LiveKit measures it from the end of speech, and
Voiceitt's end of speech arrives later than that anyway, so a small value adds nothing. A large
value only adds a fixed wait on top. In our tests `min_delay=2.0` with the default window still
ended 3 of 6 two-second pauses early.

**Alternative for the severe preset:** `turn_detection="vad"` with
`endpointing={"min_delay": 3.5}` and the Voiceitt default window. It had the same cut-off rate
and a steadier wait (p50 3.6 s, p90 3.6 s), but lower accuracy on halting speech.

### Pipecat

Keep Pipecat's default Smart Turn stop strategy and set the Voiceitt window. The service
derives `ttfs_p99_latency` (how long Pipecat waits for the final transcript) from the window.

```python
from pipecat_voiceitt import VoiceittSTTService

PRESETS = {"default": 0.75, "mild": 1.25, "moderate": 2.0, "severe": 3.0}
stt = VoiceittSTTService(
    settings=VoiceittSTTService.Settings(streaming_vad_min_silence_length=PRESETS["moderate"]),
)
```

**Alternative with a fixed wait:** a speech-timeout stop strategy with the Voiceitt default
window. It gives steadier waits but lower accuracy on halting speech. For the moderate preset,
`user_speech_timeout=2.5` (p50 and p90 2.7 s); for severe, `3.5` (3.7 s).

```python
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

user_params = LLMUserAggregatorParams(
    user_turn_strategies=UserTurnStrategies(
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=2.5)]
    ),
)
```

### Changing the preset during a call

The Voiceitt window can change mid-call. Use it to adapt to the user, or for questions that
invite slow answers, such as a date of birth or an account number.

```python
# LiveKit
stt.update_options(streaming_vad_min_silence_length=3.0)

# Pipecat
await worker.queue_frame(
    STTUpdateSettingsFrame(delta=VoiceittSTTService.Settings(streaming_vad_min_silence_length=3.0))
)
```

## Interruptions

Interruptions use the framework's VAD, not Voiceitt. In our tests Voiceitt returned no text for
coughs, clicks, breathing or knocks. LiveKit's Silero VAD with its default threshold (0.5)
detected the knocks as speech; Pipecat's (confidence 0.7) detected none of them.

- **LiveKit:** keep `interruption.resume_false_interruption=True` (the default). The agent then
  resumes when a noise interrupted it and no words followed. If noises still interrupt the agent,
  raise `interruption.min_duration` (default 0.5 s) or `silero.VAD.load(activation_threshold=...)`.
  We have not measured these.
- **Pipecat:** the defaults worked in our tests.

Do not make interruptions harder than needed. Users who speak slowly also need to stop the agent.

## Turn-detection models

LiveKit's turn detector and Pipecat's Smart Turn predict the end of a turn from words or audio.
They are trained on typical speech. On our synthetic speech with pauses they did not reliably
keep turns open: LiveKit's local model rated "I would like to" as a finished turn. Do not rely on
them alone for speakers with long pauses. Set the Voiceitt window as above.

## Limits of these numbers

The presets come from synthetic text-to-speech with inserted pauses, not from people with
atypical speech. They show how pauses are handled. Before you choose a preset for real users,
test it with recordings of the speakers you serve.

## Reference: turn-taking settings and their defaults

Defaults read from the source of livekit-agents 1.9.2 and pipecat-ai 1.18.0.

### Voiceitt

| Setting | Default | What it does |
|---|---|---|
| `streaming_vad_min_silence_length` | 0.75 s (server) | Seconds of silence after which the Voiceitt server closes a phrase and sends its final transcript. The main setting for speakers who pause. Can change during a call. |

A final transcript arrives about 0.2 to 0.3 s after the server closes the phrase. So with the
default, the final arrives about 1 s after the user stops speaking.

### LiveKit Agents

| Setting | Default | What it does |
|---|---|---|
| `turn_handling.turn_detection` | `inference.TurnDetector()` | How the user's turn ends: `"stt"` (the STT's end of speech, here Voiceitt's), `"vad"` (local VAD silence), a turn detector model, `"realtime_llm"` or `"manual"`. The default model runs in LiveKit Cloud when credentials are set, otherwise locally (`turn-detector-v1-mini`). |
| `endpointing.mode` | `"fixed"` | `"dynamic"` adapts the delay to the user's pauses (exponential average, `alpha` 0.9). |
| `endpointing.min_delay` | 0.5 s (0.3 s with the turn detector) | Minimum wait from the end of speech before the turn ends. Measured from the end of speech, so it overlaps with Voiceitt's silence window in STT mode (see below). |
| `endpointing.max_delay` | 3.0 s (2.5 s with the turn detector) | Longest wait when the turn detector thinks the user is not done. |
| `vad` | `inference.VAD("silero")`, `min_silence_duration` 0.25 s | Detects speech start and end. `silero.VAD.load()` defaults: `min_silence_duration` 0.55 s, `min_speech_duration` 0.05 s, `activation_threshold` 0.5. |
| `interruption.min_duration` | 0.5 s | Speech needed to interrupt the agent. |
| `interruption.min_words` | 0 | Words needed to interrupt the agent (needs STT). |
| `interruption.resume_false_interruption` | `True` | Resume the agent's speech when an interruption had no words. |
| `interruption.false_interruption_timeout` | 2.0 s | How long to wait for words before calling an interruption false. |
| `interruption.mode` | best available | `"adaptive"` (a model in LiveKit Cloud) or `"vad"`. |

In STT mode the turn also needs a non-empty final transcript before it ends.

### Pipecat

| Setting | Default | What it does |
|---|---|---|
| `VADParams.stop_secs` | 0.2 s | Silence before the VAD reports the user stopped speaking. |
| `VADParams.start_secs` | 0.2 s | Speech before the VAD reports the user started. |
| `VADParams.confidence` | 0.7 | Silero confidence threshold. |
| `VADParams.min_volume` | 0.6 | Minimum volume for speech. |
| User turn stop strategy | `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3())` | Smart Turn v3 (bundled model) decides from the audio whether the user finished. |
| `SmartTurnParams.stop_secs` | 3.0 s | Longest silence before the turn ends even if Smart Turn says "not finished". |
| `SpeechTimeoutUserTurnStopStrategy.user_speech_timeout` | 0.6 s | Alternative stop strategy: silence after the VAD stop before the turn ends. |
| STT safety timeout | `ttfs_p99_latency - stop_secs` | After the VAD stop, how long the stop strategies wait for a final transcript. `VoiceittSTTService` sets `ttfs_p99_latency` to the silence window plus 0.75 s. |
| `UserTurnProcessor.user_turn_stop_timeout` | 5.0 s | Ends an open turn after this much inactivity. |
| User turn start strategies | VAD, then transcription | Either starts a user turn, which interrupts the bot. |
