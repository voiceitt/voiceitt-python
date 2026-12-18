"""Endpoints and defaults, matching the official JavaScript SDK (``voiceitt-sdk-js`` 1.2.0)."""

API_URL = "https://api2.voiceitt.com"
SOCKET_URL = "https://casr-dictation-recognition.voiceitt.com"
SOCKETIO_PATH = "socket.io"

ENV_APP_ID = "VOICEITT_APP_ID"
ENV_API_KEY = "VOICEITT_API_KEY"
ENV_USER_ID = "VOICEITT_USER_ID"
ENV_API_URL = "VOICEITT_API_URL"
ENV_SOCKET_URL = "VOICEITT_SOCKET_URL"

DEFAULT_TOKEN_LIFETIME_S = 60 * 60
"""Assumed token lifetime when the server does not say."""
TOKEN_REFRESH_MARGIN_S = 5 * 60
"""Refresh this long before the token expires."""

HTTP_TIMEOUT_S = 10.0
CONNECT_TIMEOUT_S = 30.0
READY_TIMEOUT_S = 90.0
"""A socket that connects but is not ready by then is dropped, as in the JavaScript SDK."""
