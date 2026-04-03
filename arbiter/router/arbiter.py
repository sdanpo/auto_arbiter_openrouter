from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from arbiter.config import get_settings
from arbiter.persistence.store import StateStore
from arbiter.providers.anthropic_provider import AnthropicProvider
from arbiter.providers.openrouter_provider import OpenRouterProvider
from arbiter.state import ProviderState, RateLimitState, parse_rate_limit_headers

logger = logging.getLogger(__name__)


class Arbiter:
    def __init__(self, state: RateLimitState):
        self.state = state
        self.settings = get_settings()

        self.anthropic = AnthropicProvider(
            api_key=self.settings.anthropic_api_key,
            model=self.settings.anthropic_model,
        )

        self.openrouter = OpenRouterProvider(
            api_key=self.settings.openrouter_api_key,
            model=self.settings.openrouter_model,
        )

        self.state_store = StateStore(self.settings.state_file_path)

    async def chat_completion(self, request):
        """Route and execute a chat completion request."""
        async with self.state.lock:
            provider = self._pick_provider()
            current_state = self.state.provider_state

        try:
            if provider.name == "anthropic":
                response = await self.anthropic.chat_completion(request)
            else:
                response = await self.openrouter.chat_completion(request)

            # Update rate limit state if we have headers
            if hasattr(response, "_rate_limit_headers"):
                async with self.state.lock:
                    self.state.update_from_headers(response._rate_limit_headers)
                    self._check_and_update_state()

            return response

        except Exception as e:
            await self._handle_error(e, provider.name)
            raise

    async def stream_chat_completion(self, request):
        """Route and execute a streaming chat completion request."""
        async with self.state.lock:
            provider = self._pick_provider()

        if provider.name == "anthropic":
            async for chunk in await self.anthropic.chat_completion(request):
                yield chunk
        else:
            async for chunk in await self.openrouter.chat_completion(request):
                yield chunk

    def _pick_provider(self) -> object:
        """Decide which provider to use. Must be called within state.lock."""
        state = self.state.provider_state

        if state == ProviderState.OPENROUTER_FALLBACK:
            return self.openrouter
        elif state == ProviderState.RECOVERING:
            return self.anthropic
        else:  # ANTHROPIC_ACTIVE or ANTHROPIC_PROACTIVE
            return self.anthropic

    def _check_and_update_state(self) -> None:
        """Update state based on current token budget. Must be called within state.lock."""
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

    async def _handle_error(self, error: Exception, provider_name: str) -> None:
        """Handle provider errors and update state accordingly."""
        status_code = getattr(error, "status_code", None)

        async with self.state.lock:
            if provider_name == "anthropic":
                if status_code == 429 or status_code == 529:
                    self.state.provider_state = ProviderState.OPENROUTER_FALLBACK
                    self.state.fallback_reason = f"http_{status_code}"
                    self.state.fallback_since = datetime.now(timezone.utc)
                    logger.error(f"Anthropic returned {status_code}, falling back to OpenRouter")

                    # Try to extract reset time from error response
                    try:
                        if hasattr(error, "response") and hasattr(error.response, "headers"):
                            headers = dict(error.response.headers)
                            rate_limit = parse_rate_limit_headers(headers)
                            self.state.update_from_headers(rate_limit)
                    except Exception:
                        pass

                    await self.state_store.save(self.state)

    async def start_recovery_watcher(self) -> None:
        """Background task: monitor for Anthropic recovery."""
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
                    logger.info("Entering RECOVERING state to probe Anthropic")

            # Attempt probe outside the lock
            try:
                await self._probe_anthropic()
            except Exception as e:
                logger.warning(f"Probe failed: {e}")

    async def _probe_anthropic(self) -> None:
        """Send a cheap probe request to Anthropic to verify recovery."""
        try:
            from arbiter.providers.base import ChatCompletionRequest

            probe_request = ChatCompletionRequest(
                model=self.settings.anthropic_model,
                messages=[{"role": "user", "content": "1+1="}],
                max_tokens=10,
                stream=False,
            )

            response = await self.anthropic.chat_completion(probe_request)

            async with self.state.lock:
                if hasattr(response, "_rate_limit_headers"):
                    self.state.update_from_headers(response._rate_limit_headers)

                fraction = self.state.token_budget_fraction()
                if fraction and fraction > self.settings.proactive_threshold:
                    self.state.provider_state = ProviderState.ANTHROPIC_ACTIVE
                    self.state.fallback_reason = None
                    self.state.fallback_since = None
                    logger.info("Anthropic recovered, returning to ANTHROPIC_ACTIVE")
                    await self.state_store.save(self.state)

        except Exception as e:
            logger.warning(f"Probe failed, staying in fallback: {e}")
