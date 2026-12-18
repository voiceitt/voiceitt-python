# Turn-detection benchmark results

Synthetic corpus run on 2026-12-14. Recordings of a real speaker (typical speech) run on
2026-12-16, see "Real voice" below. See `README.md` for the method.

**Setup.** livekit-agents 1.9.2, pipecat-ai 1.18.0, the Voiceitt plugins from this repository,
Voiceitt production API. 39 files (352 s): 16 phrases spoken with macOS `say` (voice Samantha) at
two rates, with pauses of exact length inserted between parts; 3 copies at 8 kHz; 4 synthetic
non-speech sounds. Voiceitt events were recorded once per file and server silence window
(0.75, 1.25, 2.0 s for all speech files; 3.0 s for 21 of them) and replayed through each
framework in real time. 807 framework runs in total.

**Config names.** LiveKit: `stt/<s>` is `turn_detection="stt"` with Voiceitt silence `<s>`;
`vad/min<d>` is `turn_detection="vad"` with `endpointing.min_delay=<d>` and Voiceitt at 0.75;
`model/...` is LiveKit's local turn detector (`turn-detector-v1-mini`). Pipecat: `smart/<s>` is
the default Smart Turn v3 stop strategy with Voiceitt silence `<s>`; `timeout<t>/<s>` is
`SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=<t>)` with Voiceitt silence `<s>`.
Pipecat's `ttfs_p99_latency` is the silence window plus 0.75 s, which the plugin now sets by default.

## Findings

1. **A pause ends the turn when it is longer than the effective wait.** No setting tells a
   pause from an end: every config cut every pause longer than its wait and none shorter. The
   wait is the Voiceitt silence window in LiveKit STT mode and with Pipecat's speech timeout,
   `min_delay` in LiveKit VAD mode, and `user_speech_timeout` in Pipecat.
2. **Every second of wait adds about a second to every reply.** Latency from the real end of
   speech to the end of the turn, p50: 1.3 s at a 0.75 s window, 1.9 s at 1.25, 2.8 s at 2.0,
   3.8 s at 3.0 (LiveKit STT mode; Pipecat within 0.1 s of it).
3. **The longer Voiceitt window also improves accuracy on halting speech.** Word-by-word
   phrases: WER 30% at 0.75 s, 10% at 1.25 s and above, because Voiceitt recognizes the whole
   phrase as one segment ("please call me right" became "please call my wife"). Settings that
   only change the framework's wait (LiveKit `min_delay`, Pipecat `user_speech_timeout`) keep
   the 0.75 s window and do not get this gain.
4. **Turn-detector models did not help on this audio.** LiveKit's local model gave the same
   cut-off rate as plain VAD (37%): it rated "I would like to" as a finished turn (0.43, threshold
   0.25). Pipecat's Smart Turn avoided some 2 s cut-offs (4/6 instead of 6/6) but waits up to its
   3 s limit when unsure (p90 3.2 s). Both are trained on typical speech; synthetic speech with
   inserted pauses does not show how they behave on atypical speech.
5. **8 kHz telephony audio, upsampled, gave the same transcripts as 16 kHz** on the 3 fluent
   phrases tested. Too small to conclude; needs real telephony recordings.
6. **Non-speech sounds.** Voiceitt returned nothing for all 4. LiveKit's Silero VAD
   (`activation_threshold` 0.5) detected speech in the knocks (1/4); Pipecat's (`confidence`
   0.7) in none. With an agent speaking, that knock would start an interruption in LiveKit; its
   default `resume_false_interruption` resumes the agent when no words follow.
7. **At a 3.0 s window some finals arrive late**: 5.3 to 6.6 s after the end of speech for 4 of
   21 files (p90 5.9 s), against about 3.8 s expected. Open question for the Voiceitt backend.
8. **WER is mostly formatting.** Most errors are numbers written as digits ("45729" for "four
   five seven two nine", "March 14 1972"), which the benchmark counts as errors. Excluding them,
   the synthetic speech is recognized almost perfectly, as expected for fluent TTS.

## Real voice: one speaker, typical speech

Run on 2026-12-16. Three recordings by one team member, typical speech, a laptop microphone:
A01 (fluent), C01 (a real 2 s pause), D01 (word by word, 1.1 to 1.8 s between words), plus
three copies of A01 with 1, 2 and 3 s of the room's own background noise inserted between
"pharmacy" and "close". Voiceitt events recorded on the production API at all four windows
(`save_audio` off), replayed as above. Six files: one file is 17% of a config's cut-off rate.

1. **Recognition was perfect**: every final matched the reference text, at every window.
2. **Latency matched the synthetic runs** within about 0.2 s (LiveKit `stt/2.0`: 2.58 s p50,
   synthetic 2.77 s).
3. **A pause as long as the window is borderline.** With the 2.0 s window Voiceitt split both
   files with a 2 s pause, unlike the synthetic ones. The turn still held in both frameworks,
   because the next segment had started before the first final arrived. With the 3.0 s window a
   3 s pause ended the turn in LiveKit STT mode: the first final and the start of the next
   segment arrived at the same moment. Pipecat held, thanks to its wait for the final.
   Choose a window about 0.5 s longer than the longest pause.
4. **LiveKit's turn detector helped on real word-by-word speech** (D01 held in `model/default`,
   cut in `vad/min0.5`). One file; on synthetic speech it did not help.
5. **A late final.** In C01 the final of the second part arrived 3.9 to 4.0 s after the end of
   speech with the 0.75 and 1.25 s windows (2.5 s with 2.0). Possibly the room noise after the
   last word kept the server's speech detector open. In LiveKit VAD mode the turn then ended on
   the first part, and the second part became a new turn 0.5 s later. Added to the open
   questions for the backend.

#### Voiceitt server, real voice (from the traces)

| Audio | Server silence (s) | Files | Utterances split | Final after speech end, p50 / p90 (s) | WER |
|---|---|---|---|---|---|
| 16 kHz | 0.75 | 6 | 5/6 | 1.06 / 1.25 | 0% |
| 16 kHz | 1.25 | 6 | 4/6 | 1.76 / 1.95 | 0% |
| 16 kHz | 2.0 | 6 | 3/6 | 2.55 / 2.65 | 0% |
| 16 kHz | 3.0 | 6 | 1/6 | 3.65 / 3.72 | 0% |

#### LiveKit Agents

| Config | Files | Cut-off rate | Missed turns | Latency p50 (s) | Latency p90 (s) | WER | False barge-in |
|---|---|---|---|---|---|---|---|
| `stt/0.75` | 6 | 83% | 0 | 1.08 | 1.28 | 0% | - |
| `stt/1.25` | 6 | 67% | 0 | 1.77 | 2.09 | 0% | - |
| `stt/2.0` | 6 | 17% | 0 | 2.58 | 2.75 | 0% | - |
| `stt/0.75+min2.0` | 6 | 50% | 0 | 2.05 | 2.11 | 0% | - |
| `vad/min0.5` | 6 | 67% | 0 | 1.07 | 1.28 | 0% | - |
| `vad/min1.5` | 6 | 67% | 0 | 1.52 | 1.55 | 0% | - |
| `vad/min2.5` | 6 | 17% | 0 | 2.52 | 2.55 | 0% | - |
| `vad/dynamic` | 6 | 67% | 0 | 1.06 | 1.27 | 0% | - |
| `model/default` | 6 | 50% | 0 | 1.05 | 1.27 | 0% | - |
| `model/min1.0-max4.0` | 6 | 50% | 0 | 1.06 | 1.27 | 0% | - |
| `stt/3.0` | 6 | 17% | 0 | 3.57 | 3.89 | 0% | - |
| `vad/min3.5` | 6 | 0% | 0 | 3.52 | 3.55 | 0% | - |

Cut-off rate by pause pattern (LiveKit Agents):

| Pause pattern | `stt/0.75` | `stt/1.25` | `stt/2.0` | `stt/0.75+min2.0` | `vad/min0.5` | `vad/min1.5` | `vad/min2.5` | `vad/dynamic` | `model/default` | `model/min1.0-max4.0` | `stt/3.0` | `vad/min3.5` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no pause | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| 1 s pause | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| word by word | 1/1 | 1/1 | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| 2 s pauses | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 |
| 3 s pauses | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 |

#### Pipecat

| Config | Files | Cut-off rate | Missed turns | Latency p50 (s) | Latency p90 (s) | WER | False barge-in |
|---|---|---|---|---|---|---|---|
| `smart/0.75` | 6 | 50% | 0 | 1.45 | 1.50 | 0% | - |
| `smart/1.25` | 6 | 50% | 0 | 1.95 | 2.02 | 0% | - |
| `smart/2.0` | 6 | 17% | 0 | 2.73 | 2.75 | 0% | - |
| `timeout0.6/0.75` | 6 | 67% | 0 | 1.45 | 1.52 | 0% | - |
| `timeout1.5/0.75` | 6 | 67% | 0 | 1.65 | 1.73 | 0% | - |
| `timeout2.5/0.75` | 6 | 17% | 0 | 2.65 | 2.71 | 7% | - |
| `timeout0.6/2.0` | 6 | 17% | 0 | 2.72 | 2.76 | 0% | - |
| `timeout1.5/1.25` | 6 | 67% | 0 | 1.96 | 2.10 | 0% | - |
| `smart/3.0` | 6 | 0% | 0 | 3.70 | 3.92 | 0% | - |
| `timeout0.6/3.0` | 6 | 0% | 0 | 3.72 | 3.83 | 0% | - |
| `timeout3.5/0.75` | 6 | 0% | 0 | 3.65 | 3.70 | 7% | - |

Cut-off rate by pause pattern (Pipecat):

| Pause pattern | `smart/0.75` | `smart/1.25` | `smart/2.0` | `timeout0.6/0.75` | `timeout1.5/0.75` | `timeout2.5/0.75` | `timeout0.6/2.0` | `timeout1.5/1.25` | `smart/3.0` | `timeout0.6/3.0` | `timeout3.5/0.75` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no pause | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| 1 s pause | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| word by word | 1/1 | 1/1 | 0/1 | 1/1 | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 |
| 2 s pauses | 1/2 | 1/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 | 0/2 |
| 3 s pauses | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 |


## Plugin changes made after this benchmark

- **Pipecat: `ttfs_p99_latency` now follows the silence window** (window + 0.75 s, re-broadcast
  when the window changes mid-call). In a first run that kept a fixed 1.5 s with a 2.0 s window,
  turns ended before the final transcript arrived and reached the LLM empty. The tables use this
  value.
- **Pipecat: marking Voiceitt finals `finalized=True` was tried and rejected.** Pipecat then ends
  the turn as soon as a final arrives. But a pause longer than the Voiceitt window closes a
  segment mid-sentence, and the turn ended on it ("I need to" | "reschedule my appointment").
  Measured on the same traces:

  | Config | Cut-off rate, not finalized | Cut-off rate, finalized | Latency p50, not / finalized (s) |
  |---|---|---|---|
  | `smart/0.75` | 29% | 43% | 1.53 / 1.34 |
  | `timeout0.6/0.75` | 31% | 49% | 1.52 / 1.30 |
  | `smart/1.25` | 17% | 17% | 2.02 / 1.95 |
  | `smart/2.0` | 6% | 6% | 2.86 / 2.80 |

  Raw runs: `results/pipecat-synthetic-finalized-experiment.jsonl`.
- **Pipecat "server turns" mode (proposed in Phase 0) is not needed for pause handling.** Its
  closest stand-in, `timeout0.6/<s>`, ended turns shortly after the Voiceitt final and matched
  Smart Turn's cut-off rate at the same window. Not built.

## Limits

- Synthetic text-to-speech is fluent and clearly articulated. The results show how pauses are
  handled, not how well atypical speech is recognized, and not how turn-detector models judge
  atypical prosody.
- 16 phrases, 2 rates, one voice. Small numbers: one file is 3% of a config's cut-off rate.
- Voiceitt timing is recorded once per file and setting.
- False barge-in is measured as "user speech detected" on 4 synthetic noises, not with an agent
  talking.

## Next

Run the same grid on recordings of speakers with atypical speech, with their consent.

## Tables

#### Voiceitt server (from the traces)

| Audio | Server silence (s) | Files | Utterances split | Final after speech end, p50 / p90 (s) | WER |
|---|---|---|---|---|---|
| 16 kHz | 0.75 | 32 | 22/32 | 1.25 / 1.37 | 10% |
| 16 kHz | 1.25 | 32 | 10/32 | 1.95 / 2.16 | 9% |
| 16 kHz | 2.0 | 32 | 3/32 | 2.78 / 3.15 | 9% |
| 16 kHz | 3.0 | 21 | 2/21 | 3.76 / 5.65 | 9% |
| 8 kHz | 0.75 | 3 | 0/3 | 1.37 / 1.42 | 20% |

#### LiveKit Agents

| Config | Files | Cut-off rate | Missed turns | Latency p50 (s) | Latency p90 (s) | WER | False barge-in |
|---|---|---|---|---|---|---|---|
| `stt/0.75` | 35 | 49% | 0 | 1.31 | 1.47 | 11% | 25% |
| `stt/1.25` | 35 | 23% | 0 | 1.93 | 2.17 | 10% | 25% |
| `stt/2.0` | 35 | 6% | 0 | 2.77 | 3.20 | 10% | 25% |
| `stt/0.75+min2.0` | 35 | 20% | 0 | 2.07 | 2.08 | 11% | 25% |
| `vad/min0.5` | 35 | 37% | 0 | 1.12 | 1.43 | 11% | 25% |
| `vad/min1.5` | 35 | 29% | 0 | 1.56 | 1.57 | 11% | 25% |
| `vad/min2.5` | 35 | 6% | 0 | 2.56 | 2.57 | 11% | 25% |
| `vad/dynamic` | 35 | 37% | 0 | 1.12 | 1.43 | 11% | 25% |
| `model/default` | 35 | 37% | 0 | 1.12 | 1.44 | 11% | 25% |
| `model/min1.0-max4.0` | 35 | 34% | 0 | 1.13 | 1.66 | 11% | 25% |
| `vad/min3.5` | 21 | 0% | 0 | 3.56 | 3.57 | 11% | - |
| `stt/3.0` | 21 | 0% | 0 | 3.78 | 5.86 | 9% | - |

Cut-off rate by pause pattern (LiveKit Agents):

| Pause pattern | `stt/0.75` | `stt/1.25` | `stt/2.0` | `stt/0.75+min2.0` | `vad/min0.5` | `vad/min1.5` | `vad/min2.5` | `vad/dynamic` | `model/default` | `model/min1.0-max4.0` | `vad/min3.5` | `stt/3.0` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no pause | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/3 | 0/3 |
| 8 kHz, no pause | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | - | - |
| short answer | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| 1 s pause | 4/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | - | - |
| 1 s pause + hesitation | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | - | - |
| word by word | 2/4 | 0/4 | 0/4 | 0/4 | 3/4 | 0/4 | 0/4 | 3/4 | 3/4 | 2/4 | 0/4 | 0/4 |
| 2 s pauses | 6/6 | 6/6 | 0/6 | 3/6 | 6/6 | 6/6 | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 | 0/6 |
| 3 s pauses | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 |
| dictation, 1-2 s pauses | 2/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 |

#### Pipecat

| Config | Files | Cut-off rate | Missed turns | Latency p50 (s) | Latency p90 (s) | WER | False barge-in |
|---|---|---|---|---|---|---|---|
| `smart/0.75` | 35 | 29% | 0 | 1.53 | 3.20 | 11% | 0% |
| `smart/1.25` | 35 | 17% | 0 | 2.02 | 3.21 | 10% | 0% |
| `smart/2.0` | 35 | 6% | 0 | 2.86 | 3.23 | 10% | 0% |
| `timeout0.6/0.75` | 35 | 31% | 0 | 1.52 | 1.55 | 11% | 0% |
| `timeout1.5/0.75` | 35 | 29% | 0 | 1.72 | 1.74 | 11% | 0% |
| `timeout2.5/0.75` | 35 | 6% | 0 | 2.72 | 2.73 | 11% | 0% |
| `timeout0.6/2.0` | 35 | 6% | 0 | 2.79 | 3.19 | 10% | 0% |
| `timeout1.5/1.25` | 35 | 23% | 0 | 2.02 | 2.15 | 10% | 0% |
| `timeout3.5/0.75` | 21 | 0% | 0 | 3.72 | 3.73 | 11% | - |
| `smart/3.0` | 21 | 0% | 0 | 3.81 | 5.86 | 9% | - |
| `timeout0.6/3.0` | 21 | 0% | 0 | 3.79 | 5.83 | 9% | - |

Cut-off rate by pause pattern (Pipecat):

| Pause pattern | `smart/0.75` | `smart/1.25` | `smart/2.0` | `timeout0.6/0.75` | `timeout1.5/0.75` | `timeout2.5/0.75` | `timeout0.6/2.0` | `timeout1.5/1.25` | `timeout3.5/0.75` | `smart/3.0` | `timeout0.6/3.0` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no pause | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/3 | 0/3 | 0/3 |
| 8 kHz, no pause | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | - | - | - |
| short answer | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| 1 s pause | 1/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | - | - | - |
| 1 s pause + hesitation | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | - | - | - |
| word by word | 1/4 | 0/4 | 0/4 | 1/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| 2 s pauses | 4/6 | 4/6 | 0/6 | 6/6 | 6/6 | 0/6 | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| 3 s pauses | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 |
| dictation, 1-2 s pauses | 2/2 | 0/2 | 0/2 | 2/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |

