"""
「前端请求」→「调用 LangGraph 智能代理」→「返回 AI 响应」
整合了「Pydantic 数据模型 (UserInput/StreamInput)」+「异步 SQLAlchemy 数据库」+
「LangGraph 智能代理」+「FastAPI 路由」的所有能力，实现了[同步单次对话]和[异步流式对话]两个核心接口，是整个项目的「流量入口」。
路由分发 + 请求预处理 + 代理调用 + 响应格式化 + 异常兜底
"""

import json
import logging
from asyncio import CancelledError
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse

from langgraph.errors import GraphRecursionError

from app.ai.agent import agent_metrics
from app.api.schema.chatSchema import ChatMessage, StreamInput, UserInput
from app.services.conversation_service import (
    build_agent_kwargs,
    invoke_conversation,
    resolve_agent,
)
from app.utils.chat_utils import (
    convert_message_content_to_string,
    langchain_to_chat_message,
    remove_tool_calls,
)

logger = logging.getLogger(__name__)

chat_router = APIRouter(prefix="/chat", tags=["chat"])


@chat_router.post("/invoke")
async def invoke(user_input: UserInput) -> ChatMessage:
    return await invoke_conversation(user_input)


def _sse_response_example() -> dict[int, Any]:
    return {
        status.HTTP_200_OK: {
            "description": "Server Sent Event Response",
            "content": {
                "text/event-stream": {
                    "example": "data: {'type': 'token', 'content': 'Hello'}\n\ndata: {'type': 'token', 'content': ' World'}\n\ndata: end\n\n",
                    "schema": {"type": "string"},
                }
            },
        }
    }


def _extract_messages_from_stream_chunk(chunk: Any) -> list[Any]:
    """
    LangGraph updates can be returned either as {"messages": [...]} or as
    {"node_name": {"messages": [...]}}. Collect message lists from both shapes.
    """
    messages: list[Any] = []
    if isinstance(chunk, dict):
        chunk_messages = chunk.get("messages")
        if isinstance(chunk_messages, list):
            messages.extend(chunk_messages)
        for value in chunk.values():
            if isinstance(value, dict):
                messages.extend(_extract_messages_from_stream_chunk(value))
            elif isinstance(value, list):
                for item in value:
                    messages.extend(_extract_messages_from_stream_chunk(item))
    return messages


@chat_router.post("/stream", response_class=StreamingResponse, responses=_sse_response_example())
async def stream(user_input: StreamInput) -> StreamingResponse:
    logger.info("接收到的请求参数：%s", user_input.model_dump())
    return StreamingResponse(message_generator(user_input), media_type="text/event-stream")


async def message_generator(user_input: StreamInput) -> AsyncGenerator[str, None]:
    agent_id, agent = await resolve_agent(user_input)
    kwargs, _run_id = await build_agent_kwargs(user_input, agent)

    try:
        yield f"data: {json.dumps({'type': 'status', 'content': '后端正在处理您的请求...'})}\n\n"

        async for chunk in agent.astream(**kwargs, stream_mode="updates"):
            try:
                logger.info("Stream chunk: %s", chunk)
                messages = _extract_messages_from_stream_chunk(chunk)
                for message in messages:
                    try:
                        chat_msg = langchain_to_chat_message(message)
                    except Exception as exc:
                        logger.error("Error processing message: %s", exc)
                        continue

                    # 用户消息不回显
                    if chat_msg.type == "human":
                        continue

                    # 工具调用结果：单独作为 tool_result 推送，前端放进下拉框，而非拼进回复正文
                    if chat_msg.type == "tool":
                        tool_payload = {
                            "type": "tool_result",
                            "tool_call_id": chat_msg.tool_call_id,
                            "content": convert_message_content_to_string(chat_msg.content),
                        }
                        yield f"data: {json.dumps(tool_payload, ensure_ascii=False)}\n\n"
                        continue

                    # AI 消息：先把工具调用（传参）作为 tool_call 单独推送给下拉框
                    if chat_msg.type == "ai" and chat_msg.tool_calls:
                        call_payload = {
                            "type": "tool_call",
                            "tool_calls": [
                                {
                                    "name": tc.get("name"),
                                    "args": tc.get("args"),
                                    "id": tc.get("id"),
                                }
                                for tc in chat_msg.tool_calls
                            ],
                        }
                        yield f"data: {json.dumps(call_payload, ensure_ascii=False)}\n\n"

                    # 真正的自然语言回复内容才作为 message 推送
                    content = convert_message_content_to_string(chat_msg.content)
                    content = remove_tool_calls(content)
                    if content:
                        yield f"data: {json.dumps({'type': 'message', 'content': content}, ensure_ascii=False)}\n\n"
            except Exception as exc:
                logger.error("Error in stream processing: %s", exc)
                yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
                continue
    except GeneratorExit:
        logger.info("Stream closed by client")
        return
    except CancelledError:
        logger.info("Stream cancelled")
        return
    except GraphRecursionError as exc:
        aborts = agent_metrics.increment("recursion_aborts")
        logger.warning("Stream hit recursion limit (count=%s): %s", aborts, exc)
        degraded = (
            "抱歉，我在处理这个问题时尝试了过多步骤仍未得到结果，已自动停止以避免死循环。"
            "请尝试把问题描述得更具体一些，或拆分成更小的问题再问我。"
        )
        yield f"data: {json.dumps({'type': 'message', 'content': degraded})}\n\n"
    except Exception as exc:
        logger.error("Error in message generator: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
    finally:
        yield f"data: {json.dumps({'type': 'end'})}\n\n"
