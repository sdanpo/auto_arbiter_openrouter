from __future__ import annotations

import json
import logging
from typing import AsyncIterator

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from arbiter.providers.base import ChatCompletionRequest
from arbiter.router.arbiter import Arbiter
from arbiter.state import RateLimitState

logger = logging.getLogger(__name__)

router = APIRouter()


async def get_arbiter_from_request(request: Request) -> Arbiter:
    """Extract the Arbiter instance from the request app state."""
    return request.app.state.arbiter


async def get_state_from_request(request: Request) -> RateLimitState:
    """Extract the RateLimitState instance from the request app state."""
    return request.app.state.rate_limit_state


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible chat completions endpoint."""
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    try:
        chat_request = ChatCompletionRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid request format: {str(e)}")

    arbiter = await get_arbiter_from_request(request)

    try:
        if chat_request.stream:
            async def stream_generator():
                try:
                    async for chunk in arbiter.stream_chat_completion(chat_request):
                        yield chunk
                except Exception as e:
                    logger.error(f"Streaming error: {e}")
                    error_chunk = {
                        "error": {
                            "message": str(e),
                            "type": "server_error",
                        }
                    }
                    yield f"data: {json.dumps(error_chunk)}\n\n"

            return StreamingResponse(
                stream_generator(),
                media_type="text/event-stream",
            )
        else:
            response = await arbiter.chat_completion(chat_request)
            return response.model_dump()

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat completion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v1/models")
async def list_models(request: Request):
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": "claude-opus-4-6",
                "object": "model",
                "created": 0,
                "owned_by": "anthropic",
            },
            {
                "id": "claude-sonnet-4-6",
                "object": "model",
                "created": 0,
                "owned_by": "anthropic",
            },
            {
                "id": "claude-haiku-4-5",
                "object": "model",
                "created": 0,
                "owned_by": "anthropic",
            },
        ],
    }


@router.get("/health")
async def health(request: Request):
    """Health check with current provider state."""
    state = await get_state_from_request(request)

    async with state.lock:
        return {
            "status": "ok",
            "provider_state": state.provider_state.value,
            "tokens_remaining": state.tokens_remaining,
            "tokens_limit": state.tokens_limit,
            "tokens_reset": state.tokens_reset.isoformat() if state.tokens_reset else None,
            "fallback_reason": state.fallback_reason,
            "fallback_since": state.fallback_since.isoformat() if state.fallback_since else None,
        }
