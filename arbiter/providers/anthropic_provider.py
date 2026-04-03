from __future__ import annotations

import json
import time
from typing import AsyncIterator, Union

from anthropic import AsyncAnthropic
from anthropic.types import Message

from arbiter.providers.base import ChatCompletionRequest, ChatCompletionResponse
from arbiter.state import RateLimitHeaders, parse_rate_limit_headers


class AnthropicProvider:
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.client = AsyncAnthropic(api_key=api_key, max_retries=0)

    @property
    def name(self) -> str:
        return "anthropic"

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ChatCompletionResponse, AsyncIterator]:
        if request.stream:
            return self._stream_completion(request)
        else:
            return await self._non_stream_completion(request)

    async def _non_stream_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        system_msg = None
        messages = []

        for msg in request.messages:
            if msg.get("role") == "system":
                system_msg = msg.get("content", "")
            else:
                messages.append(msg)

        max_tokens = request.max_tokens or 4096

        response = await self.client.messages.with_raw_response.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_msg,
            messages=messages,
            temperature=request.temperature,
        )

        # Store headers on the response object
        headers = dict(response.headers)
        rate_limit_headers = parse_rate_limit_headers(headers)
        response._rate_limit_headers = rate_limit_headers

        message: Message = response.parse()

        content = ""
        if message.content and len(message.content) > 0:
            content = message.content[0].text if hasattr(message.content[0], "text") else ""

        oai_response = ChatCompletionResponse(
            id=message.id,
            object="chat.completion",
            created=int(time.time()),
            model=request.model,
            choices=[
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": self._map_stop_reason(message.stop_reason),
                }
            ],
            usage={
                "prompt_tokens": message.usage.input_tokens,
                "completion_tokens": message.usage.output_tokens,
                "total_tokens": message.usage.input_tokens + message.usage.output_tokens,
            },
        )

        # Attach rate limit headers to response
        oai_response._rate_limit_headers = rate_limit_headers
        return oai_response

    async def _stream_completion(self, request: ChatCompletionRequest) -> AsyncIterator:
        system_msg = None
        messages = []

        for msg in request.messages:
            if msg.get("role") == "system":
                system_msg = msg.get("content", "")
            else:
                messages.append(msg)

        max_tokens = request.max_tokens or 4096

        async def stream_generator():
            rate_limit_headers = None
            stop_reason = None
            input_tokens = 0
            output_tokens = 0

            async with self.client.messages.stream(
                model=self.model,
                max_tokens=max_tokens,
                system=system_msg,
                messages=messages,
                temperature=request.temperature,
            ) as stream:
                # Get initial message response for headers
                if hasattr(stream, "response") and stream.response:
                    headers = dict(stream.response.headers) if hasattr(stream.response, "headers") else {}
                    rate_limit_headers = parse_rate_limit_headers(headers)

                first_chunk = True
                async for event in stream:
                    if event.type == "message_start" and rate_limit_headers is None:
                        if hasattr(event, "message"):
                            msg = event.message
                            if msg.usage:
                                input_tokens = msg.usage.input_tokens

                    elif event.type == "content_block_delta":
                        if hasattr(event, "delta") and hasattr(event.delta, "text"):
                            chunk = {
                                "id": f"chatcmpl-{int(time.time())}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": request.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": event.delta.text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            if first_chunk:
                                chunk["choices"][0]["delta"]["role"] = "assistant"
                                first_chunk = False

                            yield f"data: {json.dumps(chunk)}\n\n"

                    elif event.type == "message_delta":
                        if hasattr(event, "delta") and hasattr(event.delta, "stop_reason"):
                            stop_reason = event.delta.stop_reason
                        if hasattr(event, "usage"):
                            output_tokens = event.usage.output_tokens

                # Final chunk with finish_reason
                final_chunk = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": self._map_stop_reason(stop_reason),
                        }
                    ],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

                # Store rate limit info on the generator itself
                if rate_limit_headers:
                    stream_generator._rate_limit_headers = rate_limit_headers

        gen = stream_generator()
        return gen

    @staticmethod
    def _map_stop_reason(stop_reason: str | None) -> str:
        if stop_reason == "end_turn":
            return "stop"
        elif stop_reason == "max_tokens":
            return "length"
        elif stop_reason == "tool_use":
            return "tool_calls"
        else:
            return "stop"
