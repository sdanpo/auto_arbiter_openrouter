from __future__ import annotations

import logging

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from arbiter.router.arbiter import Arbiter

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_arbiter(request: Request) -> Arbiter:
    return request.app.state.arbiter


@router.post("/v1/messages")
async def messages(request: Request):
    """Anthropic Messages API passthrough — used by Claude Code."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    headers = dict(request.headers)
    arbiter = _get_arbiter(request)
    stream = body.get("stream", False)

    try:
        if stream:
            async def stream_generator():
                try:
                    async for chunk in arbiter.stream_messages("/v1/messages", headers, body):
                        if isinstance(chunk, bytes):
                            yield chunk
                        else:
                            yield chunk.encode()
                except Exception as e:
                    logger.error(f"Streaming error: {e}")

            return StreamingResponse(
                stream_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            response_data = await arbiter.forward_messages("/v1/messages", headers, body)
            return JSONResponse(content=response_data)

    except Exception as e:
        logger.error(f"Messages error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
