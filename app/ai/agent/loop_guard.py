"""Agent 防死循环守卫：检测重复工具调用并提供降级回答。

核心思路：自定义 `model <-> tools` 循环里，模型若反复发出同一个工具调用
（相同工具名 + 相同参数），通常意味着陷入死循环。本模块提供纯函数判定，
供各 Agent 的 `pending_tool_calls` 路由调用，命中后短路到降级节点。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage


def normalize_tool_call(tool_call: Any) -> str:
    """把一次工具调用规范化为可比较的签名字符串。

    工具名 + 参数（参数按 key 排序，保证顺序无关）。无法序列化时回退到 str()。
    """
    if isinstance(tool_call, dict):
        name = tool_call.get("name", "")
        args = tool_call.get("args", {})
    else:
        name = getattr(tool_call, "name", "")
        args = getattr(tool_call, "args", {})

    try:
        args_repr = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        args_repr = str(args)
    return f"{name}::{args_repr}"


def is_repeating_tool_call(state: Any, window: int, max_repeats: int) -> bool:
    """判断最近的工具调用是否构成重复死循环。

    扫描 state 中最近 `window` 条 AIMessage 的 tool_calls，统计各签名出现次数，
    任一签名出现次数 >= `max_repeats` 即判定为重复循环。

    参数非法（window<=0 或 max_repeats<=1）时返回 False，视为不启用。
    """
    if window <= 0 or max_repeats <= 1:
        return False

    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    if not messages:
        return False

    counts: dict[str, int] = {}
    seen_ai = 0
    # 从尾部向前扫描，只看最近 window 条 AIMessage
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        seen_ai += 1
        for tool_call in (message.tool_calls or []):
            signature = normalize_tool_call(tool_call)
            counts[signature] = counts.get(signature, 0) + 1
            if counts[signature] >= max_repeats:
                return True
        if seen_ai >= window:
            break
    return False


def build_loop_fallback_message() -> AIMessage:
    """构造死循环短路时返回给用户的降级回答。"""
    return AIMessage(
        content=(
            "抱歉，我在处理这个问题时多次尝试了相同的查询但没有获得新的有效信息，"
            "为避免无限重试已停止。请尝试补充更具体的信息，或换一种方式描述您的问题。"
        )
    )
