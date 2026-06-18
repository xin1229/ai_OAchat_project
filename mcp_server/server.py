"""Low-risk MCP server adapter for AI ChatKit.

This module exposes the existing OA and handbook capabilities as MCP tools
without changing the FastAPI or LangGraph application paths.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
import os
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field


MCP_HOST = os.getenv("MCP_SERVER_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_SERVER_PORT", "8001"))
MCP_TRANSPORT = os.getenv("MCP_SERVER_TRANSPORT", "streamable-http")
MCP_STREAMABLE_HTTP_PATH = os.getenv("MCP_STREAMABLE_HTTP_PATH", "/mcp")
MCP_SSE_PATH = os.getenv("MCP_SSE_PATH", "/sse")
MCP_MESSAGE_PATH = os.getenv("MCP_MESSAGE_PATH", "/messages/")


mcp = FastMCP(
    "AI ChatKit MCP Server",
    host=MCP_HOST,
    port=MCP_PORT,
    streamable_http_path=MCP_STREAMABLE_HTTP_PATH,
    sse_path=MCP_SSE_PATH,
    message_path=MCP_MESSAGE_PATH,
)


def _normalize_user_name(raw: Any) -> str | None:
    """规范化模型传入的姓名：去空白，并剥离常见尾缀（的/同学/老师等），
    避免因 LLM 多带字符导致精确匹配查不到。为空返回 None。"""
    if raw is None:
        return None
    text = str(raw).strip()
    for suffix in ("的部门", "所在部门", "同学", "老师", "先生", "女士", "的"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    return text or None


def _json_safe(value: Any) -> Any:
    """Convert ORM/Pydantic/dataclass values into MCP JSON-safe structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    if hasattr(value, "dict"):
        return _json_safe(value.dict())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


@mcp.tool()
async def get_user_info(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『所在部门』『手机号』『工号』等额外文字或标点。"
            )
        ),
    ],
) -> dict[str, Any]:
    """根据用户姓名获取员工基本信息。"""
    from app.db.database import async_session_maker
    from app.db.repository.employee_repo import EmployeeRepository

    name = _normalize_user_name(user_name)
    if not name:
        return {
            "found": False,
            "error": "empty user name",
            "user_name": user_name,
        }

    async with async_session_maker() as session:
        employee = await EmployeeRepository.get_employee_by_name(
            session,
            name=name,
        )
        if not employee:
            return {
                "found": False,
                "error": "user not found",
                "user_name": name,
            }

        return {
            "found": True,
            "data": _json_safe(employee),
        }


@mcp.tool()
async def get_user_department(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询所属部门的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『所在部门』『部门』等额外文字或标点。"
            )
        ),
    ],
) -> dict[str, Any]:
    """根据用户姓名查询员工所属部门。"""
    from app.db.database import async_session_maker
    from app.db.repository.department_repo import DepartmentRepository
    from app.db.repository.employee_repo import EmployeeRepository

    name = _normalize_user_name(user_name)
    if not name:
        return {
            "found": False,
            "error": "empty user name",
            "user_name": user_name,
        }

    async with async_session_maker() as session:
        employee = await EmployeeRepository.get_employee_by_name(
            session,
            name=name,
        )
        if not employee:
            return {
                "found": False,
                "error": "user not found",
                "user_name": name,
            }

        department = await DepartmentRepository.get_department(
            session,
            department_id=employee.department_id,
        )
        if not department:
            return {
                "found": False,
                "error": "department not found",
                "user_name": name,
                "employee": _json_safe(employee),
            }

        return {
            "found": True,
            "employee": _json_safe(employee),
            "department": _json_safe(department),
        }


@mcp.tool()
def search_handbook(
    query: Annotated[
        str,
        Field(
            description=(
                "用于检索公司手册/知识库的查询关键词或问题描述，使用自然语言，聚焦待检索主题。"
            )
        ),
    ],
    k: Annotated[
        int,
        Field(description="返回的相关片段数量，默认 5，取值范围 1-10。"),
    ] = 5,
) -> dict[str, Any]:
    """根据关键词搜索公司手册和知识库内容。"""
    from app.ai.rag.rag_service import retrieve_relevant_documents

    safe_k = max(1, min(k, 10))
    docs = retrieve_relevant_documents(query=query, k=safe_k)

    return {
        "query": query,
        "count": len(docs),
        "chunks": [
            {
                "content": doc.page_content,
                "metadata": _json_safe(getattr(doc, "metadata", {})),
            }
            for doc in docs
        ],
    }


if __name__ == "__main__":
    if MCP_TRANSPORT not in {"stdio", "sse", "streamable-http"}:
        raise ValueError(
            "MCP_SERVER_TRANSPORT must be one of: stdio, sse, streamable-http"
        )
    mcp.run(transport=MCP_TRANSPORT)
