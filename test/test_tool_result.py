"""工具统一契约测试：结构化结果 + 输入校验 + 埋点装饰器 + 指标派生。

环境未安装 pytest，可直接运行：
    python3 test_tool_result.py
"""

from __future__ import annotations

import asyncio

from app.ai.agent import agent_metrics
from app.ai.tools import tool_result as tr
from app.core.config import settings


def _settings(**update):
    return settings.model_copy(update=update)


# --------------------------- 结果构造器 ---------------------------


def test_builders_shape():
    for builder, status in [
        (lambda: tr.tool_success({"a": 1}, "ok"), tr.STATUS_SUCCESS),
        (lambda: tr.tool_not_found("无"), tr.STATUS_NOT_FOUND),
        (lambda: tr.tool_need_more_info("补充"), tr.STATUS_NEED_MORE_INFO),
        (lambda: tr.tool_error("炸了"), tr.STATUS_ERROR),
    ]:
        result = builder()
        assert set(result.keys()) == {"status", "data", "message"}
        assert result["status"] == status
        assert tr.is_tool_result(result)


def test_is_tool_result_rejects_plain_dict():
    assert tr.is_tool_result({"name": "jack"}) is False
    assert tr.is_tool_result("text") is False
    assert tr.is_tool_result({"status": "weird"}) is False


# --------------------------- normalize_name ---------------------------


def test_normalize_name():
    assert tr.normalize_name("  jack  ") == "jack"
    assert tr.normalize_name("") is None
    assert tr.normalize_name("   ") is None
    assert tr.normalize_name(None) is None


# --------------------------- instrument_tool 装饰器 ---------------------------


def test_instrument_wraps_raw_success_and_counts():
    agent_metrics.reset()
    tr.settings = _settings(ENABLE_STRUCTURED_TOOL_RESULT=True, ENABLE_AGENT_METRICS=True)
    try:

        @tr.instrument_tool("demo")
        async def demo(x: int) -> dict:
            return {"value": x}

        out = asyncio.run(demo(5))
        assert out["status"] == tr.STATUS_SUCCESS
        assert out["data"] == {"value": 5}
        assert agent_metrics.get("tool_calls_total") == 1
        assert agent_metrics.get("tool_calls_failed") == 0
    finally:
        tr.settings = settings


def test_instrument_passes_through_structured_result():
    agent_metrics.reset()
    tr.settings = _settings(ENABLE_STRUCTURED_TOOL_RESULT=True, ENABLE_AGENT_METRICS=True)
    try:

        @tr.instrument_tool("demo")
        async def demo() -> dict:
            return tr.tool_not_found("空")

        out = asyncio.run(demo())
        assert out["status"] == tr.STATUS_NOT_FOUND
        # not_found 不计入失败口径
        assert agent_metrics.get("tool_calls_failed") == 0
    finally:
        tr.settings = settings


def test_instrument_converts_exception_to_error():
    agent_metrics.reset()
    tr.settings = _settings(ENABLE_STRUCTURED_TOOL_RESULT=True, ENABLE_AGENT_METRICS=True)
    try:

        @tr.instrument_tool("demo")
        async def demo() -> dict:
            raise RuntimeError("boom")

        out = asyncio.run(demo())
        assert out["status"] == tr.STATUS_ERROR
        assert "boom" in out["message"]
        assert agent_metrics.get("tool_calls_total") == 1
        assert agent_metrics.get("tool_calls_failed") == 1
    finally:
        tr.settings = settings


def test_instrument_business_error_counts_failed():
    agent_metrics.reset()
    tr.settings = _settings(ENABLE_STRUCTURED_TOOL_RESULT=True, ENABLE_AGENT_METRICS=True)
    try:

        @tr.instrument_tool("demo")
        async def demo() -> dict:
            return tr.tool_error("业务错误")

        asyncio.run(demo())
        assert agent_metrics.get("tool_calls_failed") == 1
    finally:
        tr.settings = settings


def test_instrument_disabled_structured_reraises():
    agent_metrics.reset()
    tr.settings = _settings(ENABLE_STRUCTURED_TOOL_RESULT=False, ENABLE_AGENT_METRICS=True)
    try:

        @tr.instrument_tool("demo")
        async def demo() -> dict:
            raise RuntimeError("boom")

        raised = False
        try:
            asyncio.run(demo())
        except RuntimeError:
            raised = True
        assert raised
        assert agent_metrics.get("tool_calls_failed") == 1
    finally:
        tr.settings = settings


# --------------------------- 指标派生 ---------------------------


def test_rates_derivation():
    agent_metrics.reset()
    agent_metrics.increment("tool_calls_total", 10)
    agent_metrics.increment("tool_calls_failed", 2)
    agent_metrics.increment("tasks_total", 4)
    agent_metrics.increment("tasks_completed", 3)
    agent_metrics.increment("rounds_total", 12)
    r = agent_metrics.rates()
    assert abs(r["tool_success_rate"] - 0.8) < 1e-9
    assert abs(r["task_completion_rate"] - 0.75) < 1e-9
    assert abs(r["avg_rounds"] - 3.0) < 1e-9
    agent_metrics.reset()
    empty = agent_metrics.rates()
    assert empty["tool_success_rate"] is None
    assert empty["avg_rounds"] is None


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
