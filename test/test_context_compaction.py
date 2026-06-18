"""上下文压缩模块单元测试。

运行方式：
    pytest -q test_context_compaction.py
或：
    python3 -m test_context_compaction
"""

from __future__ import annotations

import asyncio

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

from app.ai.agent import context_compaction as cc
from app.core.config import settings as default_settings


def _settings(**overrides):
    return default_settings.model_copy(update=overrides)


def _build_long_history() -> list:
    """构造一段包含工具调用配对的较长历史。"""
    return [
        HumanMessage(content="第一轮：查询张三的部门" * 20, id="h1"),
        AIMessage(
            content="",
            tool_calls=[{"name": "get_user_department", "args": {"user_name": "张三"}, "id": "call1"}],
            id="a1",
        ),
        ToolMessage(content="张三属于技术部" * 20, tool_call_id="call1", id="t1"),
        AIMessage(content="张三在技术部。" * 20, id="a2"),
        HumanMessage(content="第二轮：他的电话是多少" * 20, id="h2"),
        AIMessage(content="张三的电话是 12345678901。" * 20, id="a3"),
        HumanMessage(content="第三轮：再帮我查李四", id="h3"),
    ]


def test_inject_summary():
    base = "你是助手。"
    assert cc.inject_summary(base, "") == base
    assert cc.inject_summary(base, "   ") == base
    out = cc.inject_summary(base, "用户在查询张三")
    assert base in out
    assert "用户在查询张三" in out
    assert "历史对话摘要" in out


def test_count_tokens_positive_and_growing():
    short = [HumanMessage(content="hi", id="x")]
    longer = [HumanMessage(content="hi " * 100, id="y")]
    assert cc.count_tokens(short, "fake") > 0
    assert cc.count_tokens(longer, "fake") > cc.count_tokens(short, "fake")


def test_safe_cut_index_starts_on_human():
    messages = _build_long_history()
    cut = cc.safe_cut_index(
        messages,
        keep_recent_tokens=10,
        keep_recent_messages=1,
        model_name="fake",
    )
    # 切分点之后的保留窗口必须以 HumanMessage 开头
    assert cut == 0 or isinstance(messages[cut], HumanMessage)


def test_safe_cut_index_keeps_tool_pairs_intact():
    messages = _build_long_history()
    cut = cc.safe_cut_index(
        messages,
        keep_recent_tokens=10,
        keep_recent_messages=1,
        model_name="fake",
    )
    recent = messages[cut:]
    # 保留窗口里出现的 ToolMessage，其对应的 AIMessage(tool_calls) 必须也在窗口内
    tool_call_ids = {
        tc["id"]
        for m in recent
        if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    }
    for m in recent:
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in tool_call_ids


def test_safe_cut_index_noop_when_short():
    messages = [HumanMessage(content="hi", id="h1")]
    cut = cc.safe_cut_index(messages, 10, 4, "fake")
    assert cut == 0


def test_compact_state_noop_below_threshold():
    settings = _settings(
        ENABLE_CONTEXT_COMPACTION=True,
        CONTEXT_COMPACTION_MAX_TOKENS=10_000_000,
    )
    messages = _build_long_history()
    result = asyncio.run(
        cc.compact_state({"messages": messages}, {"configurable": {"model": "fake"}}, settings=settings)
    )
    assert result == {}


def test_compact_state_disabled():
    settings = _settings(ENABLE_CONTEXT_COMPACTION=False)
    messages = _build_long_history()
    result = asyncio.run(
        cc.compact_state({"messages": messages}, {"configurable": {"model": "fake"}}, settings=settings)
    )
    assert result == {}


def test_compact_state_with_summary():
    settings = _settings(
        ENABLE_CONTEXT_COMPACTION=True,
        ENABLE_HISTORY_SUMMARY=True,
        CONTEXT_SUMMARY_MODEL="fake",
        CONTEXT_COMPACTION_MAX_TOKENS=50,
        CONTEXT_COMPACTION_KEEP_RECENT_TOKENS=20,
        CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES=1,
    )
    messages = _build_long_history()
    result = asyncio.run(
        cc.compact_state({"messages": messages}, {"configurable": {"model": "fake"}}, settings=settings)
    )
    assert "summary" in result
    assert isinstance(result["summary"], str) and result["summary"]
    removals = result["messages"]
    assert removals and all(isinstance(m, RemoveMessage) for m in removals)
    removed_ids = {m.id for m in removals}
    # 最后一条 HumanMessage（当前轮输入）绝不能被删除
    assert "h3" not in removed_ids
    # 被删除的都是靠前的旧消息
    assert "h1" in removed_ids


def test_compact_state_trim_only_no_summary():
    settings = _settings(
        ENABLE_CONTEXT_COMPACTION=True,
        ENABLE_HISTORY_SUMMARY=False,
        CONTEXT_COMPACTION_MAX_TOKENS=50,
        CONTEXT_COMPACTION_KEEP_RECENT_TOKENS=20,
        CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES=1,
    )
    messages = _build_long_history()
    result = asyncio.run(
        cc.compact_state({"messages": messages}, {"configurable": {"model": "fake"}}, settings=settings)
    )
    assert "summary" not in result
    assert result["messages"] and all(isinstance(m, RemoveMessage) for m in result["messages"])


def test_compact_state_summary_failure_falls_back_to_noop():
    settings = _settings(
        ENABLE_CONTEXT_COMPACTION=True,
        ENABLE_HISTORY_SUMMARY=True,
        CONTEXT_SUMMARY_MODEL="fake",
        CONTEXT_COMPACTION_MAX_TOKENS=50,
        CONTEXT_COMPACTION_KEEP_RECENT_TOKENS=20,
        CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES=1,
    )

    async def _boom(*args, **kwargs):
        raise RuntimeError("summary model down")

    original = cc.summarize_messages
    cc.summarize_messages = _boom
    try:
        messages = _build_long_history()
        result = asyncio.run(
            cc.compact_state({"messages": messages}, {"configurable": {"model": "fake"}}, settings=settings)
        )
    finally:
        cc.summarize_messages = original
    # 摘要失败时放弃压缩，保证链路可用
    assert result == {}


def _run_all_without_pytest():
    """无 pytest 时的简易运行器。"""
    import types

    passed, failed = 0, 0
    g = dict(globals())
    for name, fn in g.items():
        if not (name.startswith("test_") and isinstance(fn, types.FunctionType)):
            continue
        try:
            fn()
            print(f"PASS {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {name}: {exc!r}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    raise SystemExit(_run_all_without_pytest())
