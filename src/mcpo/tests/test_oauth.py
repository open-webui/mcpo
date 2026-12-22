import asyncio
import socket
import time
from urllib.request import urlopen

import pytest

from mcpo.utils.oauth import create_oauth_provider


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


async def make_login(port: int):
    """Return a function that plays the browser and waits for the callback."""
    provider = await create_oauth_provider(
        "test",
        {"server_url": "http://localhost/mcp", "callback_port": port},
        storage_type="memory",
    )

    async def login(query: str):
        waiting = asyncio.create_task(provider.context.callback_handler())
        await asyncio.sleep(0.1)

        def visit():
            try:
                urlopen(f"http://localhost:{port}/callback?{query}", timeout=5).read()
            except OSError:
                pass  # an error callback answers 400

        await asyncio.to_thread(visit)
        return await asyncio.wait_for(waiting, timeout=5)

    return login


@pytest.mark.asyncio
async def test_second_login_uses_its_own_code():
    login = await make_login(free_port())

    assert await login("code=first&state=one") == ("first", "one")
    assert await login("code=second&state=two") == ("second", "two")


@pytest.mark.asyncio
async def test_login_works_after_a_denied_one():
    login = await make_login(free_port())

    with pytest.raises(RuntimeError, match="access_denied"):
        await login("error=access_denied&state=one")
    assert await login("code=second&state=two") == ("second", "two")


@pytest.mark.asyncio
async def test_event_loop_runs_while_waiting_for_login():
    port = free_port()
    provider = await create_oauth_provider(
        "test",
        {"server_url": "http://localhost/mcp", "callback_port": port},
        storage_type="memory",
    )

    async def visit_later():
        await asyncio.sleep(0.5)
        await asyncio.to_thread(
            lambda: urlopen(f"http://localhost:{port}/callback?code=c&state=s", timeout=5).read()
        )

    visit = asyncio.create_task(visit_later())
    started = time.monotonic()
    assert await asyncio.wait_for(provider.context.callback_handler(), timeout=5) == ("c", "s")
    await visit
    assert time.monotonic() - started < 4
