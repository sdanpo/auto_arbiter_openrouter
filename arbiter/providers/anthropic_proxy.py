from __future__ import annotations

from typing import AsyncIterator

import httpx

ANTHROPIC_BASE_URL = "https://api.anthropic.com"

_SKIP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}


def _forward_headers(headers: dict) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in _SKIP_HEADERS}


class AnthropicPassthroughProvider:
    """Transparent HTTP proxy to Anthropic API.

    Passes Claude Code's OAuth token through unchanged — no API key needed.
    """

    @property
    def name(self) -> str:
        return "anthropic"

    async def forward(self, path: str, headers: dict, body: dict) -> httpx.Response:
        """Forward a non-streaming request to Anthropic and return the raw response."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{ANTHROPIC_BASE_URL}{path}",
                headers=_forward_headers(headers),
                json=body,
                timeout=120.0,
            )
        return response

    async def stream(self, path: str, headers: dict, body: dict) -> AsyncIterator[bytes]:
        """Forward a streaming request to Anthropic, yielding raw bytes."""
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{ANTHROPIC_BASE_URL}{path}",
                headers=_forward_headers(headers),
                json=body,
                timeout=120.0,
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    yield chunk
