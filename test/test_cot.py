"""CoT 结构化推理链测试：schema / planner / trace / evidence / verifier。

环境未安装 pytest，可直接运行：
    python3 test_cot.py
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from app.ai.agent.cot import evidence as ev
from app.ai.agent.cot import planner as pl
from app.ai.agent.cot import trace as tc
from app.ai.agent.cot import verifier as vf
from app.ai.agent.cot.schema import Evidence, PlanStep, ReasoningChain, ToolTrace, VerifyResult
from app.core.config import settings


def _settings(**update):
    return settings.model_copy(update=update)


@dataclass
class _FakeDoc:
    page_content: str
    metadata: dict[str, Any]


# --------------------------- schema ---------------------------


def test_reasoning_chain_serialization():
    chain = ReasoningChain(query="q")
    chain.plan.append(PlanStep(step_id=1, agent="oa_agent", task="t", reason="r"))
    chain.add_trace(ToolTrace("tool", "act", "in", "out", "success", 1.2))
    chain.evidences.append(Evidence(rank=1, source="a.pdf", content="c", score=0.5))
    chain.verify = VerifyResult(passed=True, score=1.0, issues=[])
    chain.final_answer = "ans"

    data = chain.as_dict()
    assert data["query"] == "q"
    assert data["plan"][0]["agent"] == "oa_agent"
    assert data["traces"][0]["status"] == "success"
    assert data["evidences"][0]["source"] == "a.pdf"
    assert data["verify"]["passed"] is True
    assert data["final_answer"] == "ans"


# --------------------------- planner ---------------------------


def test_heuristic_plan_oa():
    steps = pl.heuristic_plan("查询员工 jack 的部门")
    agents = [s.agent for s in steps]
    assert "oa_agent" in agents


def test_heuristic_plan_rag():
    steps = pl.heuristic_plan("报销流程是什么")
    agents = [s.agent for s in steps]
    assert "rag_agent" in agents


def test_heuristic_plan_both_and_general():
    both = pl.heuristic_plan("员工报销制度")
    assert {"oa_agent", "rag_agent"}.issubset({s.agent for s in both})

    general = pl.heuristic_plan("今天天气怎么样")
    assert [s.agent for s in general] == ["general_agent"]


def test_make_plan_defaults_to_heuristic():
    pl.settings = _settings(COT_ENABLE_LLM_PLAN=False)
    try:
        steps = asyncio.run(pl.make_plan("查询部门"))
        assert steps[0].agent == "oa_agent"
    finally:
        pl.settings = settings


def test_parse_llm_plan_filters_invalid():
    raw = '[{"agent":"oa_agent","task":"t","reason":"r"},{"agent":"bad","task":"x"}]'
    steps = pl._parse_llm_plan(raw)
    assert len(steps) == 1
    assert steps[0].agent == "oa_agent"


# --------------------------- trace ---------------------------


def test_extract_status_from_tool_result():
    assert tc.extract_status({"status": "not_found", "data": None}) == "not_found"
    assert tc.extract_status({"status": "success", "data": 1}) == "success"
    assert tc.extract_status("plain text") == "success"
    assert tc.extract_status(None) == "not_found"
    assert tc.extract_status([]) == "not_found"


def test_record_tool_trace_appends():
    chain = ReasoningChain(query="q")
    import time

    started = time.perf_counter()
    trace = tc.record_tool_trace(chain, "get_user_info", "query", {"x": 1}, {"status": "success"}, started)
    assert trace.tool_name == "get_user_info"
    assert trace.status == "success"
    assert trace.duration_ms >= 0
    assert len(chain.traces) == 1


# --------------------------- evidence ---------------------------


def test_evidence_from_documents_scores():
    docs = [
        _FakeDoc("内容A", {"file_name": "a.pdf", "similarity": 0.2}),
        _FakeDoc("内容B", {"file_name": "b.pdf", "similarity": 0.5, "rerank_score": 0.91}),
        _FakeDoc("内容C", {}),
    ]
    evidences = ev.evidence_from_documents(docs)
    assert evidences[0].rank == 1
    assert evidences[0].source == "a.pdf"
    # similarity=0.2 -> relevance 0.8
    assert abs(evidences[0].score - 0.8) < 1e-6
    # rerank_score 优先
    assert abs(evidences[1].score - 0.91) < 1e-6
    # 无元数据 -> source unknown, score None
    assert evidences[2].source == "unknown"
    assert evidences[2].score is None


def test_evidence_from_tool_result_skips_failures():
    assert ev.evidence_from_tool_result("t", {"status": "not_found", "data": None}) is None
    assert ev.evidence_from_tool_result("t", {"status": "error", "data": None}) is None
    assert ev.evidence_from_tool_result("t", {"status": "success", "data": ""}) is None
    good = ev.evidence_from_tool_result("get_user_info", {"status": "success", "data": "jack@hr"})
    assert good is not None
    assert good.source == "get_user_info"


def test_build_evidence_prompt_includes_sources():
    evidences = [Evidence(rank=1, source="handbook.pdf", content="报销上限500", score=0.8)]
    prompt = ev.build_evidence_prompt("报销上限多少", evidences)
    assert "证据 #1" in prompt
    assert "handbook.pdf" in prompt
    assert "报销上限多少" in prompt


def test_build_evidence_prompt_no_evidence():
    prompt = ev.build_evidence_prompt("随便问问", [])
    assert "未检索到" in prompt


# --------------------------- verifier ---------------------------


def test_heuristic_verify_empty_answer():
    result = vf.heuristic_verify("", "some evidence")
    assert result.passed is False
    assert result.score == 0.0


def test_heuristic_verify_no_evidence_flags_issue():
    result = vf.heuristic_verify("这是答案", "")
    assert result.passed is False
    assert any("证据" in i for i in result.issues)


def test_heuristic_verify_pass():
    result = vf.heuristic_verify("根据证据 #1，报销上限是500元", "证据内容")
    assert result.passed is True
    assert result.score == 1.0


def test_heuristic_verify_require_citation():
    result = vf.heuristic_verify("报销上限是500元", "证据内容", require_citation=True)
    assert result.passed is False
    assert any("引用" in i for i in result.issues)


def test_verify_answer_disabled_returns_pass():
    vf.settings = _settings(ENABLE_COT=False, COT_ENABLE_VERIFIER=False)
    try:
        result = asyncio.run(vf.verify_answer("q", "", evidence_text=""))
        assert result.passed is True
        assert result.score == 1.0
    finally:
        vf.settings = settings


def test_verify_answer_enabled_runs_heuristic():
    vf.settings = _settings(ENABLE_COT=True, COT_ENABLE_VERIFIER=True, COT_VERIFY_USE_LLM=False)
    try:
        result = asyncio.run(vf.verify_answer("q", "", evidence_text="ctx"))
        assert result.passed is False
    finally:
        vf.settings = settings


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
