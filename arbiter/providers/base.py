from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Union

from pydantic import BaseModel


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    tools: list | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list
    usage: dict


class BaseProvider(ABC):
    @abstractmethod
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ChatCompletionResponse, AsyncIterator]:
        """Execute a chat completion request.

        For streaming, returns an AsyncIterator of SSE chunks.
        For non-streaming, returns a ChatCompletionResponse.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass
