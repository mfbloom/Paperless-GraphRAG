"""
OpenAI-compatible API routes.

Endpoints:
  GET  /v1/models               — list available models
  POST /v1/chat/completions     — chat with RAG (streaming + non-streaming)
"""
from __future__ import annotations

import json
import time
import uuid
from typing import AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graphrag.config import settings
from graphrag.rag.retriever import retrieve
from graphrag.rag.prompts import build_system_prompt

router = APIRouter()

MODEL_ID = "graphrag"


# ---------------------------------------------------------------------------
# Request / response models (OpenAI-compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int | None = None
    top_p: float | None = None


# ---------------------------------------------------------------------------
# Model listing
# ---------------------------------------------------------------------------

@router.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 1700000000,
                "owned_by": "graphrag",
            }
        ],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_query(messages: list[ChatMessage]) -> str:
    """Extract the last user message as the RAG query."""
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    return ""


def _build_ollama_messages(
    system_prompt: str,
    messages: list[ChatMessage],
) -> list[dict]:
    """
    Combine the RAG system prompt with the conversation history.
    Prepend the system message, then pass all user/assistant turns.
    """
    ollama_messages = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        ollama_messages.append({"role": msg.role, "content": msg.content})
    return ollama_messages


def _make_chunk(content: str, finish_reason: str | None, request_id: str) -> str:
    """Format a single SSE data chunk in OpenAI format."""
    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


# ---------------------------------------------------------------------------
# Streaming response
# ---------------------------------------------------------------------------

async def _stream_ollama(
    ollama_messages: list[dict],
    temperature: float,
    max_tokens: int | None,
    request_id: str,
) -> AsyncIterator[str]:
    """Stream Ollama chat response and translate to OpenAI SSE format."""
    url = f"{settings.ollama_url.rstrip('/')}/api/chat"
    payload: dict = {
        "model": settings.chat_model,
        "messages": ollama_messages,
        "stream": True,
        "options": {"temperature": temperature},
    }
    if max_tokens:
        payload["options"]["num_predict"] = max_tokens

    # Send opening delta with role
    opening = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(opening)}\n\n"

    async with httpx.AsyncClient(timeout=settings.ollama_chat_timeout) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                done = data.get("done", False)
                content = data.get("message", {}).get("content", "")

                if content:
                    yield _make_chunk(content, None, request_id)

                if done:
                    yield _make_chunk("", "stop", request_id)
                    yield "data: [DONE]\n\n"
                    return


# ---------------------------------------------------------------------------
# Non-streaming response
# ---------------------------------------------------------------------------

async def _call_ollama(
    ollama_messages: list[dict],
    temperature: float,
    max_tokens: int | None,
) -> str:
    """Call Ollama non-streaming and return the full response text."""
    url = f"{settings.ollama_url.rstrip('/')}/api/chat"
    payload: dict = {
        "model": settings.chat_model,
        "messages": ollama_messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if max_tokens:
        payload["options"]["num_predict"] = max_tokens

    async with httpx.AsyncClient(timeout=settings.ollama_chat_timeout) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]


# ---------------------------------------------------------------------------
# Main endpoint
# ---------------------------------------------------------------------------

@router.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    # 1. Extract query from last user message
    query = _extract_query(request.messages)
    if not query:
        raise HTTPException(status_code=400, detail="No user message found in request")

    # 2. Retrieve relevant document chunks
    try:
        contexts = retrieve(query)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Retrieval failed: {exc}")

    # 3. Build RAG system prompt
    system_prompt = build_system_prompt(contexts)

    # 4. Build message list for Ollama
    ollama_messages = _build_ollama_messages(system_prompt, request.messages)

    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # 5a. Streaming response
    if request.stream:
        return StreamingResponse(
            _stream_ollama(
                ollama_messages,
                request.temperature,
                request.max_tokens,
                request_id,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 5b. Non-streaming response
    try:
        content = await _call_ollama(
            ollama_messages,
            request.temperature,
            request.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM call failed: {exc}")

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": -1,   # Ollama doesn't always expose this
            "completion_tokens": -1,
            "total_tokens": -1,
        },
    }
