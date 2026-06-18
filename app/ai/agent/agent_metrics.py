"""进程内 Agent 稳定性计数器。

记录防死循环各层的拦截次数，供日志、自检或后续 /metrics 接口读取。
注意：计数仅存活于当前进程，重启即清零，不做持久化。
"""

from __future__ import annotations

import threading

# 已知计数项（便于 snapshot 输出固定字段，未触发也显示 0）
_KNOWN_COUNTERS = (
    "recursion_aborts",
    "loop_short_circuits",
    "tool_calls_total",
    "tool_calls_failed",
    "tasks_total",
    "tasks_completed",
    "rounds_total",
)

_lock = threading.Lock()
_counters: dict[str, int] = {name: 0 for name in _KNOWN_COUNTERS}


def increment(name: str, n: int = 1) -> int:
    """对指定计数项累加 n，返回累加后的值。"""
    with _lock:
        _counters[name] = _counters.get(name, 0) + n
        return _counters[name]


def get(name: str) -> int:
    """读取单个计数项当前值。"""
    with _lock:
        return _counters.get(name, 0)


def snapshot() -> dict[str, int]:
    """返回所有计数项的浅拷贝快照。"""
    with _lock:
        return dict(_counters)


def reset() -> None:
    """清零所有计数项（主要用于测试）。"""
    with _lock:
        for name in list(_counters.keys()):
            _counters[name] = 0


def rates() -> dict[str, float | None]:
    """基于计数项派生三项核心指标，无样本时返回 None。

    - tool_success_rate = (tool_calls_total - tool_calls_failed) / tool_calls_total
    - task_completion_rate = tasks_completed / tasks_total
    - avg_rounds = rounds_total / tasks_total
    """
    snap = snapshot()
    tool_total = snap["tool_calls_total"]
    tasks_total = snap["tasks_total"]
    return {
        "tool_success_rate": (
            (tool_total - snap["tool_calls_failed"]) / tool_total
            if tool_total
            else None
        ),
        "task_completion_rate": (
            snap["tasks_completed"] / tasks_total if tasks_total else None
        ),
        "avg_rounds": snap["rounds_total"] / tasks_total if tasks_total else None,
    }
