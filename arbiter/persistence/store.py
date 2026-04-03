from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from arbiter.state import ProviderState, RateLimitState

logger = logging.getLogger(__name__)


class StateStore:
    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

    async def load(self) -> Optional[RateLimitState]:
        """Load state from disk, or None if file doesn't exist/is invalid."""
        if not self.state_file.exists():
            return None

        try:
            with open(self.state_file, "r") as f:
                data = json.load(f)

            from datetime import datetime, timezone

            state = RateLimitState(
                provider_state=ProviderState(data.get("provider_state", "anthropic_active")),
                requests_limit=data.get("requests_limit"),
                requests_remaining=data.get("requests_remaining"),
                requests_reset=self._parse_datetime(data.get("requests_reset")),
                tokens_limit=data.get("tokens_limit"),
                tokens_remaining=data.get("tokens_remaining"),
                tokens_reset=self._parse_datetime(data.get("tokens_reset")),
                input_tokens_remaining=data.get("input_tokens_remaining"),
                input_tokens_reset=self._parse_datetime(data.get("input_tokens_reset")),
                output_tokens_remaining=data.get("output_tokens_remaining"),
                output_tokens_reset=self._parse_datetime(data.get("output_tokens_reset")),
                fallback_reason=data.get("fallback_reason"),
                fallback_since=self._parse_datetime(data.get("fallback_since")),
            )

            return state

        except Exception as e:
            logger.warning(f"Failed to load state from {self.state_file}: {e}")
            return None

    async def save(self, state: RateLimitState) -> None:
        """Save state to disk atomically."""
        from datetime import datetime

        def serialize_datetime(dt):
            if dt is None:
                return None
            return dt.isoformat()

        data = {
            "provider_state": state.provider_state.value,
            "requests_limit": state.requests_limit,
            "requests_remaining": state.requests_remaining,
            "requests_reset": serialize_datetime(state.requests_reset),
            "tokens_limit": state.tokens_limit,
            "tokens_remaining": state.tokens_remaining,
            "tokens_reset": serialize_datetime(state.tokens_reset),
            "input_tokens_remaining": state.input_tokens_remaining,
            "input_tokens_reset": serialize_datetime(state.input_tokens_reset),
            "output_tokens_remaining": state.output_tokens_remaining,
            "output_tokens_reset": serialize_datetime(state.output_tokens_reset),
            "fallback_reason": state.fallback_reason,
            "fallback_since": serialize_datetime(state.fallback_since),
            "schema_version": 1,
        }

        tmp_file = self.state_file.with_suffix(".tmp")
        try:
            with open(tmp_file, "w") as f:
                json.dump(data, f, indent=2)

            tmp_file.replace(self.state_file)
            logger.debug(f"State saved to {self.state_file}")

        except Exception as e:
            logger.error(f"Failed to save state: {e}")
            tmp_file.unlink(missing_ok=True)

    @staticmethod
    def _parse_datetime(value: Optional[str]):
        if value is None:
            return None
        try:
            from datetime import datetime

            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt
        except (ValueError, TypeError):
            return None
