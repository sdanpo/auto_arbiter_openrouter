from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class ProviderState(str, Enum):
    ANTHROPIC_ACTIVE = "anthropic_active"
    ANTHROPIC_PROACTIVE = "anthropic_proactive"
    OPENROUTER_FALLBACK = "openrouter_fallback"
    RECOVERING = "recovering"


@dataclass
class RateLimitHeaders:
    requests_limit: Optional[int] = None
    requests_remaining: Optional[int] = None
    requests_reset: Optional[datetime] = None

    tokens_limit: Optional[int] = None
    tokens_remaining: Optional[int] = None
    tokens_reset: Optional[datetime] = None

    input_tokens_limit: Optional[int] = None
    input_tokens_remaining: Optional[int] = None
    input_tokens_reset: Optional[datetime] = None

    output_tokens_limit: Optional[int] = None
    output_tokens_remaining: Optional[int] = None
    output_tokens_reset: Optional[datetime] = None


@dataclass
class RateLimitState:
    provider_state: ProviderState = ProviderState.ANTHROPIC_ACTIVE

    requests_limit: Optional[int] = None
    requests_remaining: Optional[int] = None
    requests_reset: Optional[datetime] = None

    tokens_limit: Optional[int] = None
    tokens_remaining: Optional[int] = None
    tokens_reset: Optional[datetime] = None

    input_tokens_remaining: Optional[int] = None
    input_tokens_reset: Optional[datetime] = None

    output_tokens_remaining: Optional[int] = None
    output_tokens_reset: Optional[datetime] = None

    fallback_reason: Optional[str] = None
    fallback_since: Optional[datetime] = None

    lock: asyncio.Lock = field(default_factory=asyncio.Lock, compare=False, repr=False)

    @property
    def earliest_reset(self) -> Optional[datetime]:
        candidates = [
            self.requests_reset,
            self.tokens_reset,
            self.input_tokens_reset,
            self.output_tokens_reset,
        ]
        valid = [dt for dt in candidates if dt is not None]
        return min(valid) if valid else None

    def is_on_anthropic(self) -> bool:
        return self.provider_state in (
            ProviderState.ANTHROPIC_ACTIVE,
            ProviderState.ANTHROPIC_PROACTIVE,
            ProviderState.RECOVERING,
        )

    def update_from_headers(self, headers: RateLimitHeaders) -> None:
        if headers.requests_limit is not None:
            self.requests_limit = headers.requests_limit
        if headers.requests_remaining is not None:
            self.requests_remaining = headers.requests_remaining
        if headers.requests_reset is not None:
            self.requests_reset = headers.requests_reset

        if headers.tokens_limit is not None:
            self.tokens_limit = headers.tokens_limit
        if headers.tokens_remaining is not None:
            self.tokens_remaining = headers.tokens_remaining
        if headers.tokens_reset is not None:
            self.tokens_reset = headers.tokens_reset

        if headers.input_tokens_remaining is not None:
            self.input_tokens_remaining = headers.input_tokens_remaining
        if headers.input_tokens_reset is not None:
            self.input_tokens_reset = headers.input_tokens_reset

        if headers.output_tokens_remaining is not None:
            self.output_tokens_remaining = headers.output_tokens_remaining
        if headers.output_tokens_reset is not None:
            self.output_tokens_reset = headers.output_tokens_reset

    def token_budget_fraction(self) -> Optional[float]:
        if self.tokens_limit and self.tokens_limit > 0 and self.tokens_remaining is not None:
            return self.tokens_remaining / self.tokens_limit
        return None


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def parse_rate_limit_headers(headers: dict) -> RateLimitHeaders:
    """Parse Anthropic rate-limit headers from a dict-like headers object."""
    return RateLimitHeaders(
        requests_limit=_parse_int(headers.get("anthropic-ratelimit-requests-limit")),
        requests_remaining=_parse_int(headers.get("anthropic-ratelimit-requests-remaining")),
        requests_reset=_parse_datetime(headers.get("anthropic-ratelimit-requests-reset")),
        tokens_limit=_parse_int(headers.get("anthropic-ratelimit-tokens-limit")),
        tokens_remaining=_parse_int(headers.get("anthropic-ratelimit-tokens-remaining")),
        tokens_reset=_parse_datetime(headers.get("anthropic-ratelimit-tokens-reset")),
        input_tokens_limit=_parse_int(headers.get("anthropic-ratelimit-input-tokens-limit")),
        input_tokens_remaining=_parse_int(headers.get("anthropic-ratelimit-input-tokens-remaining")),
        input_tokens_reset=_parse_datetime(headers.get("anthropic-ratelimit-input-tokens-reset")),
        output_tokens_limit=_parse_int(headers.get("anthropic-ratelimit-output-tokens-limit")),
        output_tokens_remaining=_parse_int(headers.get("anthropic-ratelimit-output-tokens-remaining")),
        output_tokens_reset=_parse_datetime(headers.get("anthropic-ratelimit-output-tokens-reset")),
    )
