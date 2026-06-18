"""工具调用统一契约：结构化结果 + 输入校验 + 埋点装饰器。

目标：让所有 LangGraph 工具返回一致的 ``{status, data, message}`` 结构，
把异常收敛为 ``error`` 而非直接抛出，使模型能区分「无数据 / 需补充信息 / 系统故障」，
从而提升工具调用成功率与任务完成率。同时统一记录工具调用计数，供离线评测。
"""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any, Awaitable, Callable

from app.ai.agent import agent_metrics
from app.core.config import settings

logger = logging.getLogger(__name__)

# 工具结果状态
STATUS_SUCCESS = "success"
STATUS_NOT_FOUND = "not_found"
STATUS_NEED_MORE_INFO = "need_more_info"
STATUS_ERROR = "error"

_STATUSES = {STATUS_SUCCESS, STATUS_NOT_FOUND, STATUS_NEED_MORE_INFO, STATUS_ERROR}

ToolResult = dict[str, Any]


def _make(status: str, data: Any = None, message: str = "") -> ToolResult:
    return {"status": status, "data": data, "message": message}


def tool_success(data: Any = None, message: str = "") -> ToolResult:
    """工具成功，附带业务数据。"""
    return _make(STATUS_SUCCESS, data=data, message=message)


def tool_not_found(message: str = "未找到相关数据。") -> ToolResult:
    """工具正常执行但无命中结果（非故障）。"""
    return _make(STATUS_NOT_FOUND, message=message)


def tool_need_more_info(message: str) -> ToolResult:
    """缺少必要输入，需要向用户澄清。"""
    return _make(STATUS_NEED_MORE_INFO, message=message)


def tool_error(message: str) -> ToolResult:
    """工具执行发生系统故障。"""
    return _make(STATUS_ERROR, message=message)


def is_tool_result(obj: Any) -> bool:
    """判断对象是否已是规范化工具结果。"""
    return isinstance(obj, dict) and obj.get("status") in _STATUSES


def normalize_name(raw: Any) -> str | None:
    """规范化人名/关键词输入：去空白；为空返回 None。"""
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def instrument_tool(
    tool_name: str,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """异步工具装饰器：记录调用计数，把异常收敛为结构化 error，成功结果统一包装。

    - ENABLE_AGENT_METRICS 开启时累加 tool_calls_total / tool_calls_failed
    - ENABLE_STRUCTURED_TOOL_RESULT 开启时：异常 -> tool_error；裸结果 -> tool_success 包装
      （已是结构化结果则原样透传，避免二次包装）
    - 关闭结构化开关时保持原始行为（成功返回原值，异常向上抛出）
    """

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            if settings.ENABLE_AGENT_METRICS:
                agent_metrics.increment("tool_calls_total")
            try:
                result = await func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - 工具边界统一兜底
                if settings.ENABLE_AGENT_METRICS:
                    agent_metrics.increment("tool_calls_failed")
                logger.warning("Tool %s failed: %s", tool_name, exc)
                if settings.ENABLE_STRUCTURED_TOOL_RESULT:
                    return tool_error(f"{tool_name} 执行失败：{exc}")
                raise

            if settings.ENABLE_AGENT_METRICS and is_tool_result(result):
                # 业务侧主动返回 not_found/error/need_more_info 时计入失败口径
                if result.get("status") in {STATUS_ERROR}:
                    agent_metrics.increment("tool_calls_failed")

            if settings.ENABLE_STRUCTURED_TOOL_RESULT and not is_tool_result(result):
                return tool_success(result)
            return result

        return wrapper

    return decorator
