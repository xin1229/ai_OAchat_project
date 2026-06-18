"""回答校验 Verifier 层：对生成答案做忠实度 / 覆盖度 / 引用核查。

分两级：
- 启发式核查（零成本、确定性）：空答案、拒答声明、是否有证据支撑、是否标注引用；
- LLM 忠实度核查（``settings.COT_VERIFY_USE_LLM`` 开启时）：判断答案是否被证据支撑。

校验不通过可由调用方触发重规划/重试。任何异常都回退为「通过」，不阻断主链路。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.ai.agent.cot.schema import Evidence, VerifyResult
from app.core.config import settings

logger = logging.getLogger(__name__)

# 模型常见的「无法回答」表述，命中说明证据不足
_REFUSAL_HINTS = [
    "无法回答",
    "没有足够",
    "未找到",
    "无法确定",
    "信息不足",
    "缺少",
    "not enough",
    "cannot find",
]


def _has_citation(answer: str) -> bool:
    return bool(re.search(r"证据\s*#?\s*\d+", answer))


def heuristic_verify(
    answer: str, evidence_text: str, *, require_citation: bool = False
) -> VerifyResult:
    """启发式校验：不调用 LLM，作为 Verifier 的基础与兜底。"""
    issues: list[str] = []
    text = (answer or "").strip()

    if not text:
        return VerifyResult(passed=False, score=0.0, issues=["最终答案为空。"])

    if not evidence_text.strip():
        issues.append("缺少可用证据支撑，答案可能存在臆测风险。")

    if any(hint in text for hint in _REFUSAL_HINTS):
        issues.append("答案表述为信息不足/无法回答，可能未覆盖用户需求。")

    if require_citation and evidence_text.strip() and not _has_citation(text):
        issues.append("答案未标注证据引用，可追溯性不足。")

    score = max(0.0, 1.0 - 0.34 * len(issues))
    return VerifyResult(passed=not issues, score=round(score, 2), issues=issues)


async def llm_faithfulness_check(
    query: str, answer: str, evidence_text: str, model: Any
) -> VerifyResult:
    """用 LLM 判断答案是否被证据支撑，失败回退为通过。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "你是回答校验器。判断「答案」是否完全由「证据」支撑、是否存在编造。\n"
                        "只输出一行：PASS 或 FAIL，后跟一句简短理由。"
                    )
                ),
                HumanMessage(
                    content=(
                        f"用户问题：{query}\n\n证据：\n{evidence_text or '（无）'}\n\n"
                        f"答案：\n{answer}"
                    )
                ),
            ]
        )
        verdict = str(response.content).strip()
        passed = verdict.upper().startswith("PASS")
        issues = [] if passed else [f"LLM 忠实度校验未通过：{verdict}"]
        return VerifyResult(passed=passed, score=1.0 if passed else 0.3, issues=issues)
    except Exception:
        logger.exception("LLM faithfulness check failed, treat as passed")
        return VerifyResult(passed=True, score=0.5, issues=[])


def _merge(*results: VerifyResult) -> VerifyResult:
    issues: list[str] = []
    for res in results:
        issues.extend(res.issues)
    passed = all(res.passed for res in results)
    score = round(min(res.score for res in results), 2) if results else 1.0
    return VerifyResult(passed=passed, score=score, issues=issues)


async def verify_answer(
    query: str,
    answer: str,
    evidences: list[Evidence] | None = None,
    *,
    evidence_text: str = "",
    model: Any | None = None,
    require_citation: bool = False,
) -> VerifyResult:
    """校验入口：启发式 +（可选）LLM 忠实度，合并为最终结果。

    Verifier 未启用时返回 ``passed=True`` 的空校验，保证默认行为不变。
    """
    if not (settings.ENABLE_COT and settings.COT_ENABLE_VERIFIER):
        return VerifyResult(passed=True, score=1.0, issues=[])

    if evidences:
        from app.ai.agent.cot.evidence import evidence_to_text

        evidence_text = evidence_text or evidence_to_text(evidences)

    base = heuristic_verify(answer, evidence_text, require_citation=require_citation)
    if settings.COT_VERIFY_USE_LLM and model is not None:
        llm_result = await llm_faithfulness_check(query, answer, evidence_text, model)
        return _merge(base, llm_result)
    return base
