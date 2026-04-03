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
