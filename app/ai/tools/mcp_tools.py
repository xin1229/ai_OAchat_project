"""LangChain tool adapters backed by the local MCP server.

LangGraph uses these as ordinary LangChain tools, while the actual business
capabilities are executed through ``mcp_server.server`` over the MCP protocol.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import suppress
from typing import Annotated, Any

import httpx
from langchain_core.tools import tool
from pydantic import Field
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamablehttp_client

from app.ai.tools.tool_result import instrument_tool


MCP_CLIENT_TRANSPORT = os.getenv("MCP_CLIENT_TRANSPORT", "streamable-http")
MCP_SERVER_BASE_URL = os.getenv("MCP_SERVER_BASE_URL", "http://127.0.0.1:8001")
MCP_STREAMABLE_HTTP_URL = os.getenv(
    "MCP_STREAMABLE_HTTP_URL",
    f"{MCP_SERVER_BASE_URL}/mcp",
)
MCP_SSE_URL = os.getenv("MCP_SSE_URL", f"{MCP_SERVER_BASE_URL}/sse")
MCP_CLIENT_POOL_SIZE = max(1, int(os.getenv("MCP_CLIENT_POOL_SIZE", "3")))
MCP_HTTP_MAX_CONNECTIONS = max(1, int(os.getenv("MCP_HTTP_MAX_CONNECTIONS", "20")))
MCP_HTTP_MAX_KEEPALIVE_CONNECTIONS = max(
    1,
    int(os.getenv("MCP_HTTP_MAX_KEEPALIVE_CONNECTIONS", "10")),
)


class PooledMCPClient:
    """Lazy MCP HTTP/SSE ClientSession pool for LangGraph tool calls."""

    def __init__(self, pool_size: int = MCP_CLIENT_POOL_SIZE) -> None:
        self._pool_size = pool_size
        self._init_lock = asyncio.Lock()
        self._dispatch_lock = asyncio.Lock()
        self._queues: list[asyncio.Queue[Any]] = []
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._next_worker_index = 0

    async def _worker(self, queue: asyncio.Queue[Any]) -> None:
        try:
            if MCP_CLIENT_TRANSPORT == "streamable-http":
                async with streamablehttp_client(
                    MCP_STREAMABLE_HTTP_URL,
                    httpx_client_factory=_create_local_http_client,
                ) as (
                    read,
                    write,
                    _,
                ):
                    await self._serve_queue(queue, read, write)
            elif MCP_CLIENT_TRANSPORT == "sse":
                async with sse_client(
                    MCP_SSE_URL,
                    httpx_client_factory=_create_local_http_client,
                ) as (read, write):
                    await self._serve_queue(queue, read, write)
            else:
                raise ValueError(
                    "MCP_CLIENT_TRANSPORT must be one of: streamable-http, sse"
                )
        except Exception as exc:
            while True:
                try:
                    request = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if request is None:
                    continue
                _, _, future = request
                if not future.cancelled():
                    future.set_exception(exc)
            raise

    async def _serve_queue(self, queue: asyncio.Queue[Any], read: Any, write: Any) -> None:
        async with ClientSession(read, write) as session:
            await session.initialize()
            while True:
                request = await queue.get()
                if request is None:
                    return

                tool_name, arguments, future = request
                if future.cancelled():
                    continue

                try:
                    result = await session.call_tool(tool_name, arguments)
                    future.set_result(result)
                except Exception as exc:
                    future.set_exception(exc)

    def _pool_ready(self) -> bool:
        return (
            len(self._queues) == self._pool_size
            and len(self._worker_tasks) == self._pool_size
            and all(not task.done() for task in self._worker_tasks)
        )

    async def _ensure_pool(self) -> list[asyncio.Queue[Any]]:
        if self._pool_ready():
            return self._queues

        async with self._init_lock:
            if not self._pool_ready():
                await self._close_pool_locked()
                self._queues = [asyncio.Queue() for _ in range(self._pool_size)]
                self._worker_tasks = [
                    asyncio.create_task(self._worker(queue))
                    for queue in self._queues
                ]
                for task in self._worker_tasks:
                    task.add_done_callback(_consume_task_exception)
                self._next_worker_index = 0
            return self._queues

    async def _select_queue(self) -> asyncio.Queue[Any]:
        queues = await self._ensure_pool()
        async with self._dispatch_lock:
            index = self._next_worker_index % len(queues)
            self._next_worker_index += 1
            return queues[index]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        queue = await self._select_queue()
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await queue.put((tool_name, arguments, future))
        result = await future
        return _normalize_tool_result(result)

    async def close(self) -> None:
        async with self._init_lock:
            await self._close_pool_locked()

    async def _close_pool_locked(self) -> None:
        for queue, task in zip(self._queues, self._worker_tasks):
            if not task.done():
                await queue.put(None)
        if self._worker_tasks:
            with suppress(Exception):
                await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._queues = []
        self._worker_tasks = []
        self._next_worker_index = 0


_mcp_client = PooledMCPClient()


def _create_local_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    kwargs: dict[str, Any] = {
        "follow_redirects": True,
        "trust_env": False,
        "limits": httpx.Limits(
            max_connections=MCP_HTTP_MAX_CONNECTIONS,
            max_keepalive_connections=MCP_HTTP_MAX_KEEPALIVE_CONNECTIONS,
        ),
    }
    kwargs["timeout"] = timeout if timeout is not None else httpx.Timeout(30.0)
    if headers is not None:
        kwargs["headers"] = headers
    if auth is not None:
        kwargs["auth"] = auth
    return httpx.AsyncClient(**kwargs)


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    with suppress(BaseException):
        task.exception()


def _extract_text_content(result: Any) -> str:
    texts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            texts.append(text)
    return "\n".join(texts)


def _normalize_tool_result(result: Any) -> Any:
    if getattr(result, "isError", False):
        error_text = _extract_text_content(result) or "MCP tool execution failed"
        raise RuntimeError(error_text)

    structured_content = getattr(result, "structuredContent", None)
    if structured_content is not None:
        return structured_content

    text_content = _extract_text_content(result)
    if not text_content:
        return None

    try:
        return json.loads(text_content)
    except json.JSONDecodeError:
        return text_content


async def _call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    return await _mcp_client.call_tool(tool_name, arguments)


async def close_mcp_client() -> None:
    """Close the shared MCP HTTP/SSE client session."""
    await _mcp_client.close()


@tool
@instrument_tool("get_user_info")
async def get_user_info(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『所在部门』『手机号』『工号』等任何额外文字或标点。"
            )
        ),
    ],
) -> dict[str, Any]:
    """根据用户姓名获取员工基本信息（工号、性别、职位、电话、邮箱、所属部门 id 等）。"""
    return await _call_mcp_tool(
        "get_user_info",
        {"user_name": user_name},
    )


@tool
@instrument_tool("get_user_department")
async def get_user_department(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询所属部门的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『所在部门』『部门』等任何额外文字或标点。"
            )
        ),
    ],
) -> dict[str, Any]:
    """根据用户姓名查询其所属部门信息。"""
    return await _call_mcp_tool(
        "get_user_department",
        {"user_name": user_name},
    )


@tool
@instrument_tool("search_handbook")
async def search_handbook(
    query: Annotated[
        str,
        Field(
            description=(
                "用于检索公司手册/知识库的查询关键词或问题描述，使用自然语言，"
                "应聚焦待检索的主题（如「报销流程」「年假天数」），不要附带与检索无关的寒暄。"
            )
        ),
    ],
    k: Annotated[
        int,
        Field(description="返回的相关片段数量，默认 5，取值范围 1-10。"),
    ] = 5,
) -> dict[str, Any]:
    """根据关键词搜索公司手册和知识库内容。"""
    return await _call_mcp_tool(
        "search_handbook",
        {
            "query": query,
            "k": k,
        },
    )
