"""Authentication: sign-in, token refresh, and a token provider that keeps the token fresh.

An App ID and API key are exchanged for a short-lived JWT and a refresh token. The provider renews
the JWT before it expires and on demand (when the recognition server refuses it). Unlike a browser
client, a server-side agent still holds the API key, so when the refresh token itself is refused the
provider signs in again instead of giving up.

Never ship the API key to a browser or mobile app. Run this code server-side.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import aiohttp

from ._constants import (
    API_URL,
    DEFAULT_TOKEN_LIFETIME_S,
    ENV_API_KEY,
    ENV_API_URL,
    ENV_APP_ID,
    ENV_USER_ID,
    HTTP_TIMEOUT_S,
    TOKEN_REFRESH_MARGIN_S,
)
from .errors import ErrorReason, VoiceittError

logger = logging.getLogger("voiceitt.auth")

TokenListener = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class AppCredentials:
    """Credentials of a Voiceitt API application.

    Attributes:
        app_id: Application ID from the Voiceitt developer portal.
        api_key: API key from the Voiceitt developer portal.
        user_id: Optional end-user ID (max 36 characters) to sign in a specific user of the app.
    """

    app_id: str
    api_key: str
    user_id: str | None = None

    def __post_init__(self) -> None:
        if not self.app_id or not self.api_key:
            raise ValueError("app_id and api_key are required")
        if self.user_id is not None and len(self.user_id) > 36:
            raise ValueError("user_id must be at most 36 characters")

    def __repr__(self) -> str:
        return f"AppCredentials(app_id={self.app_id!r}, api_key='***', user_id={self.user_id!r})"

    @classmethod
    def from_env(
        cls,
        app_id: str | None = None,
        api_key: str | None = None,
        user_id: str | None = None,
    ) -> AppCredentials:
        """Build credentials from arguments, falling back to environment variables.

        Reads ``VOICEITT_APP_ID``, ``VOICEITT_API_KEY`` and ``VOICEITT_USER_ID``.

        Raises:
            ValueError: If the App ID or API key is missing.
        """
        resolved_app_id = app_id or os.environ.get(ENV_APP_ID)
        resolved_api_key = api_key or os.environ.get(ENV_API_KEY)
        if not resolved_app_id or not resolved_api_key:
            raise ValueError(
                f"Voiceitt credentials are required: pass app_id and api_key, "
                f"or set {ENV_APP_ID} and {ENV_API_KEY}"
            )
        return cls(
            app_id=resolved_app_id,
            api_key=resolved_api_key,
            user_id=user_id or os.environ.get(ENV_USER_ID) or None,
        )


@dataclass(frozen=True)
class AuthTokens:
    """Tokens returned by sign-in and refresh.

    Attributes:
        token: JWT used to open recognition connections.
        expires_at: When ``token`` expires, in seconds since the Unix epoch.
        refresh_token: Token used to obtain new tokens.
        refresh_expires_at: When ``refresh_token`` expires, in seconds since the Unix epoch.
    """

    token: str
    expires_at: float
    refresh_token: str
    refresh_expires_at: float | None

    def __repr__(self) -> str:
        return (
            f"AuthTokens(expires_at={self.expires_at!r}, "
            f"refresh_expires_at={self.refresh_expires_at!r})"
        )

    @classmethod
    def from_response(cls, data: Any, *, now: float | None = None) -> AuthTokens:
        """Parse an auth response. Timestamps arrive in milliseconds since the epoch."""
        if not isinstance(data, dict) or not data.get("token") or not data.get("refresh_token"):
            raise VoiceittError(ErrorReason.SERVER_ERROR, "Malformed auth response")
        current = time.time() if now is None else now
        expires_ms = data.get("token_expires_at")
        refresh_ms = data.get("refresh_token_expires_at")
        return cls(
            token=str(data["token"]),
            expires_at=(
                float(expires_ms) / 1000.0
                if isinstance(expires_ms, (int, float))
                else current + DEFAULT_TOKEN_LIFETIME_S
            ),
            refresh_token=str(data["refresh_token"]),
            refresh_expires_at=(
                float(refresh_ms) / 1000.0 if isinstance(refresh_ms, (int, float)) else None
            ),
        )


class AuthClient:
    """Calls the Voiceitt HTTP auth endpoints.

    Args:
        api_url: Base URL of the HTTP API. Defaults to ``VOICEITT_API_URL`` or production.
        http_session: Session to use. One is created (and owned) when omitted.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        *,
        api_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        timeout: float = HTTP_TIMEOUT_S,
    ) -> None:
        self._api_url = (api_url or os.environ.get(ENV_API_URL) or API_URL).rstrip("/")
        self._session = http_session
        self._owns_session = http_session is None
        self._timeout = aiohttp.ClientTimeout(total=timeout)

    async def sign_in(self, credentials: AppCredentials) -> AuthTokens:
        """Sign in with an App ID and API key (speaker-independent recognition)."""
        body: dict[str, str] = {"app_id": credentials.app_id, "api_key": credentials.api_key}
        if credentials.user_id:
            body["user_id"] = credentials.user_id
        return await self._post(
            "/v1/auth/login/user_id", body, rejected=ErrorReason.INVALID_CREDENTIALS
        )

    async def refresh(self, refresh_token: str) -> AuthTokens:
        """Exchange a refresh token for new tokens."""
        return await self._post(
            "/v1/auth/refresh_token",
            {"refresh_token": refresh_token},
            rejected=ErrorReason.AUTH_FAILED,
        )

    async def aclose(self) -> None:
        """Close the HTTP session if this client created it."""
        if self._owns_session and self._session is not None:
            await self._session.close()
        self._session = None

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def _post(self, path: str, body: dict[str, str], *, rejected: ErrorReason) -> AuthTokens:
        try:
            async with self._http().post(
                f"{self._api_url}{path}", json=body, timeout=self._timeout
            ) as response:
                if response.status in (400, 401, 403):
                    raise VoiceittError(rejected, f"Auth request refused ({response.status})")
                if response.status >= 400:
                    raise VoiceittError(
                        ErrorReason.SERVER_ERROR, f"Auth request failed ({response.status})"
                    )
                data = await response.json(content_type=None)
        except VoiceittError:
            raise
        except asyncio.TimeoutError:
            raise VoiceittError(ErrorReason.CONNECT_TIMEOUT, "Auth request timed out") from None
        except aiohttp.ClientError as exc:
            # The request body holds the API key: do not chain the exception.
            raise VoiceittError(
                ErrorReason.CONNECT_ERROR, f"Auth request failed ({type(exc).__name__})"
            ) from None
        return AuthTokens.from_response(data)


class TokenProvider:
    """Holds a valid JWT for an application and keeps it fresh.

    Refreshes ``refresh_margin`` seconds before expiry and on :meth:`force_refresh`. Listeners are
    told about every new token, so live connections can forward it with ``refresh_token``.

    Args:
        credentials: Application credentials.
        auth_client: HTTP auth client, not closed by the provider. One is created (and owned)
            when omitted.
        api_url: Base URL of the HTTP API for the client created here (e.g. a staging server).
        refresh_margin: Seconds before expiry at which to refresh.
    """

    def __init__(
        self,
        credentials: AppCredentials,
        *,
        auth_client: AuthClient | None = None,
        api_url: str | None = None,
        refresh_margin: float = TOKEN_REFRESH_MARGIN_S,
    ) -> None:
        self._credentials = credentials
        self._client = auth_client or AuthClient(api_url=api_url)
        self._owns_client = auth_client is None
        self._refresh_margin = refresh_margin
        self._tokens: AuthTokens | None = None
        self._listeners: list[TokenListener] = []
        self._in_flight: asyncio.Task[AuthTokens] | None = None
        self._timer: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def tokens(self) -> AuthTokens | None:
        """Current tokens, or ``None`` before the first sign-in."""
        return self._tokens

    def add_listener(self, listener: TokenListener) -> None:
        """Call ``listener(token)`` whenever the token changes."""
        self._listeners.append(listener)

    def remove_listener(self, listener: TokenListener) -> None:
        """Stop calling ``listener``. Only that listener is removed."""
        if listener in self._listeners:
            self._listeners.remove(listener)

    async def get_tokens(self) -> AuthTokens:
        """Return valid tokens, signing in or refreshing first when needed."""
        tokens = self._tokens
        if tokens is not None and tokens.expires_at - time.time() > self._refresh_margin:
            return tokens
        return await self._renew(refresh_first=tokens is not None)

    async def force_refresh(self) -> AuthTokens:
        """Replace the token now, e.g. after the server refused it.

        Concurrent callers share one request.
        """
        return await self._renew(refresh_first=self._tokens is not None)

    async def aclose(self) -> None:
        """Stop scheduled refreshes. Idempotent."""
        self._closed = True
        for task in (self._timer, self._in_flight):
            if task is not None and not task.done():
                task.cancel()
        self._timer = None
        self._listeners.clear()
        if self._owns_client:
            await self._client.aclose()

    async def _renew(self, *, refresh_first: bool) -> AuthTokens:
        if self._closed:
            raise VoiceittError(ErrorReason.CLOSED, "Token provider is closed")
        if self._in_flight is None or self._in_flight.done():
            self._in_flight = asyncio.create_task(self._renew_inner(refresh_first))
        return await asyncio.shield(self._in_flight)

    async def _renew_inner(self, refresh_first: bool) -> AuthTokens:
        tokens: AuthTokens | None = None
        current = self._tokens
        if refresh_first and current is not None and not self._refresh_expired(current):
            try:
                tokens = await self._client.refresh(current.refresh_token)
            except VoiceittError as exc:
                if exc.reason is not ErrorReason.AUTH_FAILED:
                    raise
                logger.info("refresh token refused, signing in again")
        if tokens is None:
            tokens = await self._client.sign_in(self._credentials)
        self._tokens = tokens
        self._schedule(tokens)
        await self._notify(tokens.token)
        return tokens

    @staticmethod
    def _refresh_expired(tokens: AuthTokens) -> bool:
        return tokens.refresh_expires_at is not None and tokens.refresh_expires_at <= time.time()

    def _schedule(self, tokens: AuthTokens) -> None:
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()
        delay = max(0.0, tokens.expires_at - time.time() - self._refresh_margin)
        self._timer = asyncio.create_task(self._refresh_later(delay))

    async def _refresh_later(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self._timer = None
        try:
            await self._renew(refresh_first=True)
        except VoiceittError as exc:
            # Nothing awaits a scheduled refresh. The next get_tokens or force_refresh retries.
            logger.warning("scheduled token refresh failed", extra={"reason": exc.reason.value})

    async def _notify(self, token: str) -> None:
        for listener in list(self._listeners):
            try:
                await listener(token)
            except Exception:
                logger.exception("token listener failed")
