"""任务规划 Plan 层：把用户问题分解为可执行步骤。

默认使用零成本的关键词启发式规划（``heuristic_plan``）；
当 ``settings.COT_ENABLE_LLM_PLAN`` 开启时尝试 LLM 分解（``llm_plan``），
失败自动回退启发式，遵循「保留 fallback」原则。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.ai.agent.cot.schema import PlanStep
from app.core.config import settings

logger = logging.getLogger(__name__)

# 集中维护意图关键词，collaborative_agent 等可统一引用，避免多处重复
OA_KEYWORDS = [
    "员工",
    "部门",
    "电话",
    "手机",
    "手机号",
    "号码",
    "联系方式",
    "邮箱",
    "岗位",
    "职位",
    "工号",
    "组织",
    "通讯录",
]

RAG_KEYWORDS = [
    "制度",
    "手册",
    "知识库",
    "报销",
    "请假",
    "流程",
    "规则",
    "政策",
    "文档",
    "规定",
    "考勤",
    "社保",
    "公积金",
    "福利",
    "银行卡",
    "怎么办",
]

_VALID_AGENTS = {"oa_agent", "rag_agent", "general_agent"}


def contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword.lower() in lowered for keyword in keywords)


def heuristic_plan(query: str) -> list[PlanStep]:
    """基于关键词的启发式规划：无 LLM 调用，确定性强。"""
    steps: list[PlanStep] = []
    if contains_any(query, OA_KEYWORDS):
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                agent="oa_agent",
                task="查询员工、部门、通讯录或组织相关信息",
                reason="用户问题包含 OA/人员/部门相关意图",
            )
        )
    if contains_any(query, RAG_KEYWORDS):
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                agent="rag_agent",
                task="检索公司制度、手册、流程或知识库文档",
                reason="用户问题包含制度/知识库相关意图",
            )
        )
    if not steps:
        steps.append(
            PlanStep(
                step_id=1,
                agent="general_agent",
                task="回答普通问题",
                reason="未识别到内部 OA 或知识库检索需求",
            )
        )
    return steps


def _parse_llm_plan(raw: str) -> list[PlanStep]:
    """解析 LLM 返回的 JSON 计划，非法项跳过；无有效步骤抛错由上层回退。"""
    text = raw.strip()
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("plan is not a list")

    steps: list[PlanStep] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        agent = str(item.get("agent", "")).strip()
        if agent not in _VALID_AGENTS:
            continue
        steps.append(
            PlanStep(
                step_id=len(steps) + 1,
                agent=agent,
                task=str(item.get("task", "")).strip() or "执行子任务",
                reason=str(item.get("reason", "")).strip() or "LLM 规划",
            )
        )
    if not steps:
        raise ValueError("no valid plan step parsed")
    return steps


async def llm_plan(query: str, model: Any) -> list[PlanStep]:
    """用 LLM 把问题分解为多步计划，失败时回退启发式规划。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "你是任务规划助手。把用户问题分解为可执行步骤，只能使用以下 agent：\n"
                        "- oa_agent：查询员工/部门/组织/联系方式\n"
                        "- rag_agent：检索公司制度/手册/流程/知识库\n"
                        "- general_agent：普通问答\n"
                        "只输出 JSON 数组，每项形如 "
                        '{"agent": "...", "task": "...", "reason": "..."}，不要解释。'
                    )
                ),
                HumanMessage(content=f"用户问题：{query}"),
            ]
        )
        return _parse_llm_plan(str(response.content))
    except Exception:
        logger.exception("LLM plan failed, fallback to heuristic plan")
        return heuristic_plan(query)


async def make_plan(query: str, model: Any | None = None) -> list[PlanStep]:
    """规划入口：按配置选择启发式或 LLM 规划。"""
    if settings.COT_ENABLE_LLM_PLAN and model is not None:
        return await llm_plan(query, model)
    return heuristic_plan(query)
