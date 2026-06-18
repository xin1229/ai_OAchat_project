"""工具调用 Trace 层：把一次工具/子 Agent 执行归一为 ``ToolTrace``。

复用 ``tool_result`` 的 ``{status, data, message}`` 契约提取状态，
统一记录入参/出参/状态/耗时，串入 ``ReasoningChain``。
"""

from __future__ import annotations

import time
from typing import Any

from app.ai.agent.cot.schema import ReasoningChain, ToolTrace

_KNOWN_STATUSES = {"success", "not_found", "need_more_info", "error", "empty", "unknown"}


def extract_status(output: Any) -> str:
    """从工具/子 Agent 输出中提取状态，兼容结构化结果与裸返回。"""
    if isinstance(output, dict):
        status = output.get("status")
        if status in _KNOWN_STATUSES:
            return str(status)
        if status is not None:
            return str(status)
    if output in (None, "", [], {}):
        return "not_found"
    return "success"


def build_tool_trace(
    tool_name: str,
    action: str,
    input_data: Any,
    output_data: Any,
    started_at: float,
) -> ToolTrace:
    """构造一条工具追踪记录。``started_at`` 取自 ``time.perf_counter()``。"""
    return ToolTrace(
        tool_name=tool_name,
        action=action,
        input=input_data,
        output=output_data,
        status=extract_status(output_data),
        duration_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )


def record_tool_trace(
    chain: ReasoningChain,
    tool_name: str,
    action: str,
    input_data: Any,
    output_data: Any,
    started_at: float,
) -> ToolTrace:
    """构造并追加一条追踪到推理链，返回该条记录。"""
    trace = build_tool_trace(tool_name, action, input_data, output_data, started_at)
    chain.add_trace(trace)
    return trace
