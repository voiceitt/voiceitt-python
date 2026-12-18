# Turn-detection benchmark

Measures how LiveKit Agents and Pipecat end the user's turn when Voiceitt is the STT, on speech
with pauses: how often the turn ends while the speaker is still mid-sentence, how long it takes
to end after they really finish, the word error rate, and whether non-speech sounds would
interrupt the agent.

## How it works

1. **Corpus.** Audio files with known speech boundaries. `make_synthetic.py` builds them with
   macOS `say`, joining phrase parts with pauses of exact length. Recorded audio goes in
   `audio/<name>/` with a manifest (`make_recorded.py`).
2. **Voiceitt traces.** `record_traces.py` streams every file in real time to the real Voiceitt
   API, once per server silence window (`streaming_vad_min_silence_length`), and saves each
   server event with the amount of audio sent when it arrived. This is the only step that uses
   Voiceitt credits.
3. **Framework replay.** `run_livekit.py` and `run_pipecat.py` play each file in real time
   through the framework's real turn-taking code: Silero VAD, the real Voiceitt plugin, and
   LiveKit's `AgentSession` or Pipecat's `UserTurnProcessor`. A local fake Voiceitt server
   replays the recorded events at the same points in the audio. No LLM or TTS.
4. **Report.** `report.py` scores the runs (`metrics.py`) and prints Markdown tables.

## Metrics

- **Cut-off rate:** share of utterances where the framework ended a turn more than 50 ms before
  the speaker's real end of speech.
- **Missed turns:** utterances where no turn ended after the real end of speech within the
  4 s tail plus 1.5 s.
- **Latency:** time from the real end of speech to the first turn end after it.
- **WER:** word error rate of all turns' text against the reference. Numbers written as digits
  count as errors against spelled-out references.
- **False barge-in:** share of non-speech files where the framework detected the user starting
  to speak (VAD speech start or a transcript). With an agent talking, that would interrupt it.

## Running

Clone `voiceitt-python`, `pipecat-voiceitt` and `livekit-plugins-voiceitt` side by side,
run `uv sync --all-extras` in each plugin, and run these commands from `bench/`:

```bash
python3 make_synthetic.py
uv run --project .. python record_traces.py audio/synthetic/manifest.json \
    --env ../../pipecat-voiceitt/.env --silence 0.75 1.25 2.0
../../livekit-plugins-voiceitt/.venv/bin/python run_livekit.py audio/synthetic/manifest.json
../../pipecat-voiceitt/.venv/bin/python run_pipecat.py audio/synthetic/manifest.json
python3 report.py audio/synthetic/manifest.json
```

Results append to `results/*.jsonl`. Rerunning skips finished runs, so an interrupted grid
continues where it stopped. Audio, traces and results are not committed (`.gitignore`): traces
of recorded speech contain transcripts.

## Limits

- Synthetic speech is fluent text-to-speech with inserted pauses. It tests pause handling, not
  recognition of atypical articulation. Accuracy on atypical speech needs recordings of
  atypical speakers.
- The "slow" voice variant uses `say -r 110`. The voice only slowed down slightly.
- False barge-in uses synthetic noises and measures whether user speech is detected, not a
  full interruption with an agent talking.
- Voiceitt's behavior is recorded once per file and setting. Server latency varies from run to
  run.
