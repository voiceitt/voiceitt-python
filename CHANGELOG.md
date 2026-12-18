# Changelog

All notable changes to this project are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-18

### Added

- `RecognitionSession`: streaming recognition over the Voiceitt Socket.IO API with readiness
  handling, retries with backoff and jitter, token refresh, reconnect with buffered audio, and a
  move to a new server instance on `pre_shutdown` without losing audio.
- `TokenProvider`: sign-in with App ID and API key, scheduled and on-demand refresh, and a new
  sign-in when the refresh token is refused.
- Framework-agnostic events: `SpeechStarted`, `Interim`, `SpeechEnded`, `Final`,
  `SegmentClosed`, `Usage`, `Ready`, `Reconnecting`, `SessionError`.
- Classified errors (`ErrorReason`), including distinct capacity and rate-limit reasons.
- `voiceitt.testing.FakeVoiceittServer`: a local fake of the API for tests.
- `save_audio` is off unless explicitly enabled.
- `VoiceittError.hint`: what the developer can do about capacity, stream-limit, credit and
  credential errors.
