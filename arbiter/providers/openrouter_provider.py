from __future__ import annotations

import json
import time
from typing import AsyncIterator, Union

import httpx

from arbiter.providers.base import ChatCompletionRequest, ChatCompletionResponse


class OpenRouterProvider:
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1"

    @property
    def name(self) -> str:
        return "openrouter"

    # ------------------------------------------------------------------ #
    # OpenAI-compatible interface (existing /v1/chat/completions path)
    # ------------------------------------------------------------------ #

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ChatCompletionResponse, AsyncIterator]:
        if request.stream:
            return self._stream_completion(request)
        else:
            return await self._non_stream_completion(request)

    async def _non_stream_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        async with httpx.AsyncClient() as client:
            payload = {
                "model": self.model,
                "messages": request.messages,
                "max_tokens": request.max_tokens or 4096,
                "stream": False,
            }

            if request.temperature is not None:
                payload["temperature"] = request.temperature

            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=60.0,
            )

            response.raise_for_status()
            data = response.json()

            oai_response = ChatCompletionResponse(**data)
            return oai_response

    async def _stream_completion(self, request: ChatCompletionRequest) -> AsyncIterator:
        async def stream_generator():
            async with httpx.AsyncClient() as client:
                payload = {
                    "model": self.model,
                    "messages": request.messages,
                    "max_tokens": request.max_tokens or 4096,
                    "stream": True,
                }

                if request.temperature is not None:
                    payload["temperature"] = request.temperature

                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }

                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=60.0,
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                yield "data: [DONE]\n\n"
                            else:
                                try:
                                    yield f"data: {data_str}\n\n"
                                except json.JSONDecodeError:
                                    pass

        return stream_generator()

    # ------------------------------------------------------------------ #
    # Anthropic Messages API interface (fallback for /v1/messages path)
    # ------------------------------------------------------------------ #

    def _anthropic_to_openai_body(self, body: dict) -> dict:
        """Convert Anthropic Messages API request body to OpenAI format."""
        messages = list(body.get("messages", []))
        system = body.get("system")
        if system:
            messages = [{"role": "system", "content": system}] + messages

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": body.get("max_tokens", 4096),
            "stream": body.get("stream", False),
        }
        if body.get("temperature") is not None:
            payload["temperature"] = body["temperature"]
        return payload

    def _openai_to_anthropic_response(self, data: dict, original_model: str) -> dict:
        """Convert OpenAI response to Anthropic Messages API format."""
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason", "stop")
        stop_reason = "end_turn" if finish_reason == "stop" else "max_tokens"
        usage = data.get("usage", {})

        return {
            "id": data.get("id", "msg_openrouter"),
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": content}],
            "model": original_model,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        }

    async def forward_anthropic_request(self, body: dict, original_model: str) -> dict:
        """Accept Anthropic-format request body, return Anthropic-format response dict."""
        openai_body = self._anthropic_to_openai_body(body)
        openai_body["stream"] = False
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=openai_body,
                headers=headers,
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()
        return self._openai_to_anthropic_response(data, original_model)

    async def stream_anthropic_request(self, body: dict, original_model: str) -> AsyncIterator:
        """Stream Anthropic-format request via OpenRouter, yielding Anthropic SSE events."""
        openai_body = self._anthropic_to_openai_body(body)
        openai_body["stream"] = True
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async def generator():
            # Emit Anthropic-compatible preamble
            yield (
                "data: "
                + json.dumps({
                    "type": "message_start",
                    "message": {
                        "id": f"msg_or_{int(time.time())}",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": original_model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                })
                + "\n\n"
            )
            yield (
                "data: "
                + json.dumps({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                })
                + "\n\n"
            )

            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=openai_body,
                    headers=headers,
                    timeout=120.0,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk["choices"][0].get("delta", {})
                            text = delta.get("content")
                            if text:
                                yield (
                                    "data: "
                                    + json.dumps({
                                        "type": "content_block_delta",
                                        "index": 0,
                                        "delta": {"type": "text_delta", "text": text},
                                    })
                                    + "\n\n"
                                )
                        except (json.JSONDecodeError, KeyError):
                            pass

            yield "data: " + json.dumps({"type": "content_block_stop", "index": 0}) + "\n\n"
            yield (
                "data: "
                + json.dumps({
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 0},
                })
                + "\n\n"
            )
            yield "data: " + json.dumps({"type": "message_stop"}) + "\n\n"

        return generator()
