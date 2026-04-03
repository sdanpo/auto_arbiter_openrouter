from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import AsyncIterator

import httpx

from arbiter.config import get_settings
from arbiter.persistence.store import StateStore
from arbiter.providers.anthropic_proxy import AnthropicPassthroughProvider
from arbiter.providers.openrouter_provider import OpenRouterProvider
from arbiter.state import ProviderState, RateLimitState, parse_rate_limit_headers

logger = logging.getLogger(__name__)


class Arbiter:
    def __init__(self, state: RateLimitState):
        self.state = state
        self.settings = get_settings()

        self.anthropic = AnthropicPassthroughProvider()

        self.openrouter = OpenRouterProvider(
            api_key=self.settings.openrouter_api_key,
            model=self.settings.openrouter_model,
        )

        self.state_store = StateStore(self.settings.state_file_path)

    # ------------------------------------------------------------------ #
    # Anthropic Messages API passthrough (/v1/messages from Claude Code)
    # ------------------------------------------------------------------ #

    async def forward_messages(
        self, path: str, headers: dict, body: dict
    ) -> dict:
        """Route a non-streaming /v1/messages request."""
        async with self.state.lock:
            use_fallback = self.state.provider_state == ProviderState.OPENROUTER_FALLBACK

        if use_fallback:
            logger.info("Routing to OpenRouter (fallback active)")
            return await self.openrouter.forward_anthropic_request(
                body, body.get("model", self.settings.anthropic_model)
            )

        # Try Anthropic first
        response = await self.anthropic.forward(path, headers, body)

        if response.status_code == 429 or response.status_code == 529:
            await self._handle_anthropic_rate_limit(response)
            logger.warning(f"Anthropic {response.status_code} — falling back to OpenRouter")
            return await self.openrouter.forward_anthropic_request(
                body, body.get("model", self.settings.anthropic_model)
            )

        response.raise_for_status()

        # Update rate limit state from response headers
        async with self.state.lock:
            rate_limit = parse_rate_limit_headers(dict(response.headers))
            self.state.update_from_headers(rate_limit)
            self._check_and_update_state()

        return response.json()

    async def stream_messages(
        self, path: str, headers: dict, body: dict
    ) -> AsyncIterator:
        """Route a streaming /v1/messages request."""
        async with self.state.lock:
            use_fallback = self.state.provider_state == ProviderState.OPENROUTER_FALLBACK

        if use_fallback:
            logger.info("Routing stream to OpenRouter (fallback active)")
            gen = await self.openrouter.stream_anthropic_request(
                body, body.get("model", self.settings.anthropic_model)
            )
            async for chunk in gen:
                yield chunk
            return

        # Try Anthropic first — need to probe the status before streaming
        try:
            async for chunk in self.anthropic.stream(path, headers, body):
                yield chunk
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (429, 529):
                await self._handle_anthropic_rate_limit(e.response)
                logger.warning(f"Anthropic {e.response.status_code} — falling back to OpenRouter stream")
                gen = await self.openrouter.stream_anthropic_request(
                    body, body.get("model", self.settings.anthropic_model)
                )
                async for chunk in gen:
                    yield chunk
            else:
                raise

    # ------------------------------------------------------------------ #
    # State management helpers
    # ------------------------------------------------------------------ #

    async def _handle_anthropic_rate_limit(self, response: httpx.Response) -> None:
        async with self.state.lock:
            self.state.provider_state = ProviderState.OPENROUTER_FALLBACK
            self.state.fallback_reason = f"http_{response.status_code}"
            self.state.fallback_since = datetime.now(timezone.utc)
            try:
                rate_limit = parse_rate_limit_headers(dict(response.headers))
                self.state.update_from_headers(rate_limit)
            except Exception:
                pass
        await self.state_store.save(self.state)

    def _check_and_update_state(self) -> None:
        fraction = self.state.token_budget_fraction()

        if self.state.provider_state == ProviderState.ANTHROPIC_ACTIVE:
            if fraction is not None and fraction < self.settings.proactive_threshold:
                self.state.provider_state = ProviderState.ANTHROPIC_PROACTIVE
                logger.warning(f"Tokens low: {fraction:.1%} remaining, switching to proactive mode")

        elif self.state.provider_state == ProviderState.ANTHROPIC_PROACTIVE:
            if self.state.tokens_remaining is not None and self.state.tokens_remaining <= 0:
                self.state.provider_state = ProviderState.OPENROUTER_FALLBACK
                self.state.fallback_reason = "tokens_exhausted"
                self.state.fallback_since = datetime.now(timezone.utc)
                logger.error("Tokens exhausted, falling back to OpenRouter")

    async def start_recovery_watcher(self) -> None:
        """Background task: monitor for Anthropic recovery after rate limit."""
        while True:
            await asyncio.sleep(10)

            async with self.state.lock:
                if self.state.provider_state != ProviderState.OPENROUTER_FALLBACK:
                    continue

                now = datetime.now(timezone.utc)
                earliest_reset = self.state.earliest_reset

                if earliest_reset is None:
                    continue

                hysteresis_seconds = self.settings.recovery_hysteresis_seconds
                reset_with_hysteresis = earliest_reset.replace(
                    second=earliest_reset.second + hysteresis_seconds
                )

                if now >= reset_with_hysteresis:
                    self.state.provider_state = ProviderState.RECOVERING
                    logger.info("Entering RECOVERING state, will probe Anthropic on next request")
