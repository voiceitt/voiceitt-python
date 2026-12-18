from __future__ import annotations

import asyncio

import pytest

from voiceitt import AppCredentials, AuthClient, ErrorReason, VoiceittError
from voiceitt.testing import FakeVoiceittServer


async def test_sign_in_and_reuse(server: FakeVoiceittServer) -> None:
    provider = server.token_provider()
    first = await provider.get_tokens()
    second = await provider.get_tokens()
    assert first == second
    assert server.logins == 1
    await provider.aclose()


async def test_scheduled_refresh_notifies_listeners() -> None:
    async with FakeVoiceittServer(token_lifetime=0.3) as server:
        provider = server.token_provider(refresh_margin=0.1)
        seen: list[str] = []

        async def listener(token: str) -> None:
            seen.append(token)

        provider.add_listener(listener)
        first = await provider.get_tokens()
        await asyncio.sleep(0.5)
        assert server.refreshes >= 1
        assert seen[0] == first.token
        assert seen[-1] != first.token
        provider.remove_listener(listener)
        await provider.aclose()


async def test_refused_refresh_signs_in_again(server: FakeVoiceittServer) -> None:
    provider = server.token_provider()
    await provider.get_tokens()
    server.refuse_refresh = True
    tokens = await provider.force_refresh()
    assert server.logins == 2
    assert tokens.token in server.valid_tokens
    await provider.aclose()


async def test_concurrent_force_refresh_shares_one_request(server: FakeVoiceittServer) -> None:
    provider = server.token_provider()
    await provider.get_tokens()
    results = await asyncio.gather(*(provider.force_refresh() for _ in range(5)))
    assert len({r.token for r in results}) == 1
    assert server.refreshes == 1
    await provider.aclose()


async def test_closed_provider_refuses(server: FakeVoiceittServer) -> None:
    provider = server.token_provider()
    await provider.aclose()
    with pytest.raises(VoiceittError) as info:
        await provider.get_tokens()
    assert info.value.reason is ErrorReason.CLOSED


async def test_network_failure_is_retryable_and_hides_the_key() -> None:
    client = AuthClient(api_url="http://127.0.0.1:9")  # nothing listens on the discard port
    with pytest.raises(VoiceittError) as info:
        await client.sign_in(AppCredentials("app", "secret-value"))
    assert info.value.reason is ErrorReason.CONNECT_ERROR
    assert info.value.retryable
    assert "secret-value" not in str(info.value)
    assert info.value.__cause__ is None
    await client.aclose()
