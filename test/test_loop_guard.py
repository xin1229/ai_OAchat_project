"""防死循环守卫测试：loop_guard 纯函数 + agent_metrics 计数 + recursion_limit 注入。

环境未安装 pytest，可直接运行：
    python3 test_loop_guard.py
"""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.ai.agent import agent_metrics
from app.ai.agent.loop_guard import (
    build_loop_fallback_message,
    is_repeating_tool_call,
    normalize_tool_call,
)
from app.api.schema.chatSchema import UserInput
from app.core.config import settings


def _tool_call(name: str, args: dict, call_id: str = "1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _ai_with_calls(name: str, args: dict, call_id: str = "1") -> AIMessage:
    return AIMessage(content="", tool_calls=[_tool_call(name, args, call_id)])


# --------------------------- normalize_tool_call ---------------------------


def test_normalize_is_order_independent():
    a = normalize_tool_call(_tool_call("search", {"q": "x", "k": 3}))
    b = normalize_tool_call(_tool_call("search", {"k": 3, "q": "x"}))
    assert a == b


def test_normalize_distinguishes_name_and_args():
    assert normalize_tool_call(_tool_call("a", {"q": 1})) != normalize_tool_call(
        _tool_call("b", {"q": 1})
    )
    assert normalize_tool_call(_tool_call("a", {"q": 1})) != normalize_tool_call(
        _tool_call("a", {"q": 2})
    )


# --------------------------- is_repeating_tool_call ---------------------------


def test_repeating_same_call_hits_threshold():
    state = {
        "messages": [
            HumanMessage(content="hi"),
            _ai_with_calls("get_user_info", {"name": "jack"}),
            ToolMessage(content="not found", tool_call_id="1"),
            _ai_with_calls("get_user_info", {"name": "jack"}),
        ]
    }
    assert is_repeating_tool_call(state, window=6, max_repeats=2) is True


def test_distinct_calls_not_flagged():
    state = {
        "messages": [
            _ai_with_calls("get_user_info", {"name": "jack"}),
            _ai_with_calls("get_user_info", {"name": "rose"}),
            _ai_with_calls("get_user_department", {"name": "jack"}),
        ]
    }
    assert is_repeating_tool_call(state, window=6, max_repeats=2) is False


def test_window_limits_scan():
    # 两次相同调用，但被 window=1 限制为只看最近 1 条 AIMessage
    state = {
        "messages": [
            _ai_with_calls("get_user_info", {"name": "jack"}),
            HumanMessage(content="再查一次"),
            _ai_with_calls("get_user_info", {"name": "jack"}),
        ]
    }
    assert is_repeating_tool_call(state, window=1, max_repeats=2) is False
    assert is_repeating_tool_call(state, window=6, max_repeats=2) is True


def test_no_tool_calls_returns_false():
    state = {"messages": [HumanMessage(content="hi"), AIMessage(content="hello")]}
    assert is_repeating_tool_call(state, window=6, max_repeats=2) is False


def test_empty_messages_returns_false():
    assert is_repeating_tool_call({"messages": []}, window=6, max_repeats=2) is False


def test_invalid_params_disable_guard():
    state = {"messages": [_ai_with_calls("x", {})], }
    assert is_repeating_tool_call(state, window=0, max_repeats=2) is False
    assert is_repeating_tool_call(state, window=6, max_repeats=1) is False


# --------------------------- fallback message ---------------------------


def test_fallback_message_non_empty():
    msg = build_loop_fallback_message()
    assert isinstance(msg, AIMessage)
    assert msg.content.strip()
    assert not msg.tool_calls


# --------------------------- agent_metrics ---------------------------


def test_metrics_increment_and_snapshot():
    agent_metrics.reset()
    assert agent_metrics.get("loop_short_circuits") == 0
    assert agent_metrics.increment("loop_short_circuits") == 1
    agent_metrics.increment("recursion_aborts", 2)
    snap = agent_metrics.snapshot()
    assert snap["loop_short_circuits"] == 1
    assert snap["recursion_aborts"] == 2
    agent_metrics.reset()
    assert agent_metrics.snapshot()["loop_short_circuits"] == 0


# --------------------------- recursion_limit 注入 ---------------------------


def test_build_agent_kwargs_injects_recursion_limit():
    from app.ai.agent.agents import get_agent
    from app.services.conversation_service import build_agent_kwargs

    agent = get_agent("oa-assistant")
    user_input = UserInput(message="hi", thread_id="t-loopguard-test")
    kwargs, _run_id = asyncio.run(build_agent_kwargs(user_input, agent))
    assert kwargs["config"]["recursion_limit"] == settings.AGENT_RECURSION_LIMIT


def _run_all_without_pytest() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for test in tests:
        test()
        passed += 1
        print(f"PASS {test.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all_without_pytest()
