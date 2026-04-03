from __future__ import annotations


def oai_to_anthropic_messages(oai_messages: list) -> tuple[str | None, list]:
    """
    Convert OpenAI message format to Anthropic format.

    Returns: (system_text, messages_list)
    """
    system_text = None
    messages = []

    for msg in oai_messages:
        role = msg.get("role")
        content = msg.get("content", "")

        if role == "system":
            system_text = content
        elif role in ("user", "assistant"):
            messages.append({
                "role": role,
                "content": content,
            })

    return system_text, messages


def anthropic_to_oai_response(anthropic_msg, model: str, request_id: str = None) -> dict:
    """Convert Anthropic Message to OpenAI ChatConfiguration format."""
    import time

    if request_id is None:
        request_id = f"chatcmpl-{int(time.time() * 1000) % 1000000}"

    content = ""
    if anthropic_msg.content and len(anthropic_msg.content) > 0:
        first_block = anthropic_msg.content[0]
        if hasattr(first_block, "text"):
            content = first_block.text

    finish_reason = "stop"
    if anthropic_msg.stop_reason == "end_turn":
        finish_reason = "stop"
    elif anthropic_msg.stop_reason == "max_tokens":
        finish_reason = "length"
    elif anthropic_msg.stop_reason == "tool_use":
        finish_reason = "tool_calls"

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": anthropic_msg.usage.input_tokens,
            "completion_tokens": anthropic_msg.usage.output_tokens,
            "total_tokens": anthropic_msg.usage.input_tokens + anthropic_msg.usage.output_tokens,
        },
    }


def anthropic_stream_chunk_to_oai(chunk_data: dict, model: str) -> dict | None:
    """Convert Anthropic streaming chunk to OpenAI format."""
    chunk_type = chunk_data.get("type")

    if chunk_type == "content_block_delta":
        delta = chunk_data.get("delta", {})
        if delta.get("type") == "text_delta":
            return {
                "id": f"chatcmpl-{chunk_data.get('index', 0)}",
                "object": "chat.completion.chunk",
                "created": int(__import__("time").time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": delta.get("text", "")},
                        "finish_reason": None,
                    }
                ],
            }

    elif chunk_type == "message_delta":
        delta = chunk_data.get("delta", {})
        stop_reason = delta.get("stop_reason")

        finish_reason = "stop"
        if stop_reason == "end_turn":
            finish_reason = "stop"
        elif stop_reason == "max_tokens":
            finish_reason = "length"
        elif stop_reason == "tool_use":
            finish_reason = "tool_calls"

        return {
            "id": f"chatcmpl-{chunk_data.get('index', 0)}",
            "object": "chat.completion.chunk",
            "created": int(__import__("time").time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }
            ],
        }

    return None
