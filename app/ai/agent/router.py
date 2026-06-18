"""分层路由 Router：把用户问题分流到「简单 / 协作 / 监督」三层。

策略：规则初筛（零成本、确定性）+ LLM 精判（仅在规则模棱两可时调用）。
- 简单任务      → oa-agent / rag-agent / general-agent
- 复杂流程明确   → collaborative-agent
- 开放式探索     → muti-agent-supervisor

任何 LLM 调用失败都回退规则结果，规则无结论时回退 settings.ROUTER_FALLBACK_AGENT，保证不阻断主链路。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from app.ai.agent.cot.planner import OA_KEYWORDS, RAG_KEYWORDS, contains_any
from app.ai.llm import get_model
from app.core.config import settings

logger = logging.getLogger(__name__)

Tier = Literal["simple", "collaborative", "supervisor"]

# tier + 简单子目标 → 注册表中的 agent_id
SIMPLE_AGENT_IDS = {
    "oa": "oa-agent",
    "rag": "rag-agent",
    "general": "general-agent",
}
COLLABORATIVE_AGENT_ID = "collaborative-agent"
SUPERVISOR_AGENT_ID = "muti-agent-supervisor"

# 复杂但流程明确：含明显的「多步/先后/对比/汇总」信号
COMPLEX_CUES = [
    "先", "再", "然后", "接着", "并且", "同时", "之后",
    "对比", "比较", "汇总", "统计", "结合", "分别",
]

# 开放式探索：含「全面/调研/探索/不确定范围」信号
OPEN_ENDED_CUES = [
    "调研", "探索", "全面", "尽可能", "深入", "梳理一下",
    "有哪些", "都有什么", "整理所有", "不确定", "随便看看",
]


@dataclass
class RouteDecision:
    """一次路由判定结果。"""

    tier: Tier
    agent_id: str
    reason: str
    source: str  # rule / llm / fallback


def _simple_decision(domain: str, reason: str, source: str = "rule") -> RouteDecision:
    return RouteDecision(
        tier="simple",
        agent_id=SIMPLE_AGENT_IDS[domain],
        reason=reason,
        source=source,
    )


def rule_route(message: str) -> tuple[RouteDecision, bool]:
    """规则初筛：返回 (判定, 是否高置信)。低置信时由上层决定是否调 LLM 精判。"""
    text = message or ""
    has_oa = contains_any(text, OA_KEYWORDS)
    has_rag = contains_any(text, RAG_KEYWORDS)
    has_complex = any(cue in text for cue in COMPLEX_CUES)
    has_open = any(cue in text for cue in OPEN_ENDED_CUES)

    # 1) 开放式探索信号最优先 → 监督层动态调度
    if has_open:
        return (
            RouteDecision(
                tier="supervisor",
                agent_id=SUPERVISOR_AGENT_ID,
                reason="命中开放式探索信号，交由监督者动态调度",
                source="rule",
            ),
            True,
        )

    # 2) 多步/先后/对比 或 同时涉及 OA+RAG → 复杂但流程明确 → 协作层
    if has_complex or (has_oa and has_rag):
        return (
            RouteDecision(
                tier="collaborative",
                agent_id=COLLABORATIVE_AGENT_ID,
                reason="命中多步/复合信号，走协作链路（规划-执行-校验）",
                source="rule",
            ),
            True,
        )

    # 3) 单一明确领域 → 简单层
    if has_oa:
        return (_simple_decision("oa", "单一 OA/人事意图"), True)
    if has_rag:
        return (_simple_decision("rag", "单一知识库/制度意图"), True)

    # 4) 无关键词命中 → 低置信，倾向 general，但交给 LLM 精判
    return (_simple_decision("general", "未命中领域关键词，暂判通用问答"), False)


def _map_llm_result(data: dict[str, Any]) -> RouteDecision | None:
    """把 LLM 返回的分类结果映射为 RouteDecision，非法返回 None。"""
    tier = str(data.get("tier", "")).strip().lower()
    reason = str(data.get("reason", "")).strip() or "LLM 路由"
    if tier == "simple":
        agent = str(data.get("simple_agent", "")).strip().lower()
        if agent not in SIMPLE_AGENT_IDS:
            agent = "general"
        return _simple_decision(agent, reason, source="llm")
    if tier == "collaborative":
        return RouteDecision("collaborative", COLLABORATIVE_AGENT_ID, reason, "llm")
    if tier == "supervisor":
        return RouteDecision("supervisor", SUPERVISOR_AGENT_ID, reason, "llm")
    return None


async def llm_route(message: str, model: Any) -> RouteDecision | None:
    """LLM 精判：把问题分类为 simple/collaborative/supervisor，失败返回 None 由上层回退。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "你是任务路由分类器。判断用户问题应交给哪一层处理，只输出一个 JSON 对象。\n"
                        "可选 tier：\n"
                        "- simple：单一明确的简单问题。需再给出 simple_agent：\n"
                        "    oa（员工/部门/联系方式）、rag（制度/手册/知识库）、general（普通问答）。\n"
                        "- collaborative：复杂但流程明确，需要多步规划+执行+校验（如先查员工再查制度并汇总）。\n"
                        "- supervisor：开放式探索，范围不确定、需动态决定调用哪些能力。\n"
                        '输出格式：{"tier":"...","simple_agent":"oa|rag|general|null","reason":"..."}，不要解释。'
                    )
                ),
                HumanMessage(content=f"用户问题：{message}"),
            ]
        )
        raw = str(response.content).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            raw = match.group(0)
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        return _map_llm_result(data)
    except Exception:
        logger.exception("LLM route failed, fallback to rule decision")
        return None


async def route(message: str, agent_config: dict[str, Any] | None = None) -> RouteDecision:
    """路由入口：规则高置信直接返回；低置信且开启 ROUTER_USE_LLM 时调 LLM 精判。"""
    decision, confident = rule_route(message)
    if confident:
        logger.debug("Router(rule): tier=%s agent=%s reason=%s",
                     decision.tier, decision.agent_id, decision.reason)
        return decision

    if settings.ROUTER_USE_LLM:
        model = get_model(settings.ROUTER_LLM_MODEL or settings.DEFAULT_MODEL)
        llm_decision = await llm_route(message, model)
        if llm_decision is not None:
            logger.debug("Router(llm): tier=%s agent=%s reason=%s",
                         llm_decision.tier, llm_decision.agent_id, llm_decision.reason)
            return llm_decision

    logger.debug("Router(rule-lowconf): tier=%s agent=%s", decision.tier, decision.agent_id)
    return decision
