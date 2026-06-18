"""
Minimal collaborative multi-agent workflow.

Flow:
planner -> executor -> final -> critic
"""

import json
import re
import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import MessagesState, StateGraph

from app.ai.llm import get_model, settings
from app.ai.agent.cot.planner import make_plan
from app.ai.agent.cot.verifier import verify_answer
from app.ai.tools.mcp_tools import get_user_department, get_user_info, search_handbook


class MultiAgentState(MessagesState):
    user_query: str
    plan: list[dict[str, Any]]
    agent_outputs: dict[str, Any]
    final_answer: str
    critic_result: dict[str, Any]
    trace: list[dict[str, Any]]
    retry_count: int


OA_KEYWORDS = [
    "员工",
    "部门",
    "电话",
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
]


def _latest_user_query(state: MultiAgentState) -> str:
    if state.get("user_query"):
        return state["user_query"]
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword.lower() in text.lower() for keyword in keywords)


def _extract_user_name(query: str) -> str | None:
    patterns = [
        r"([A-Za-z][A-Za-z0-9_\- ]{0,30})\s*(?:是哪个部门|在哪个部门|的部门|的电话|的邮箱|的信息|联系方式)",
        r"(?:查询|查一下|查看)\s*([A-Za-z][A-Za-z0-9_\- ]{0,30})",
        r"([\u4e00-\u9fa5]{2,4})\s*(?:是哪个部门|在哪个部门|的部门|的电话|的邮箱|的信息|联系方式)",
        r"(?:查询|查一下|查看)\s*([\u4e00-\u9fa5]{2,4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def _append_trace(
    state: MultiAgentState,
    agent: str,
    action: str,
    input_data: Any,
    output_data: Any,
    started_at: float,
) -> list[dict[str, Any]]:
    trace = list(state.get("trace", []))
    trace.append(
        {
            "agent": agent,
            "action": action,
            "input": input_data,
            "output": output_data,
            "duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
        }
    )
    return trace


async def planner_node(state: MultiAgentState) -> dict[str, Any]:
    started_at = time.perf_counter()
    query = _latest_user_query(state)

    # CoT 规划层：默认关键词启发式，COT_ENABLE_LLM_PLAN 开启时用 LLM 分解
    model = get_model(settings.DEFAULT_MODEL) if settings.COT_ENABLE_LLM_PLAN else None
    plan_steps = await make_plan(query, model=model)
    plan = [step.as_dict() for step in plan_steps]

    trace = _append_trace(state, "planner_agent", "create_plan", query, plan, started_at)
    return {
        "user_query": query,
        "plan": plan,
        "agent_outputs": {},
        "final_answer": "",
        "critic_result": {},
        "trace": trace,
        "retry_count": state.get("retry_count", 0),
    }


async def _run_oa_agent(query: str) -> dict[str, Any]:
    user_name = _extract_user_name(query)
    if not user_name:
        return {
            "agent": "oa_agent",
            "status": "need_more_info",
            "content": "需要提供具体员工姓名，才能查询员工或部门信息。",
        }

    if any(keyword in query for keyword in ["部门", "组织"]):
        result = await get_user_department.ainvoke({"user_name": user_name})
        tool_name = "get_user_department"
    else:
        result = await get_user_info.ainvoke({"user_name": user_name})
        tool_name = "get_user_info"

    return {
        "agent": "oa_agent",
        "status": "success",
        "tool": tool_name,
        "tool_args": {"user_name": user_name},
        "content": result,
    }


async def _run_rag_agent(query: str, agent_outputs: dict[str, Any]) -> dict[str, Any]:
    context_parts = [query]
    if agent_outputs.get("oa_agent"):
        context_parts.append(f"OA 查询结果：{agent_outputs['oa_agent']}")
    search_query = "\n".join(context_parts)
    result = await search_handbook.ainvoke({"query": search_query})
    return {
        "agent": "rag_agent",
        "status": "success" if result else "empty",
        "tool": "search_handbook",
        "tool_args": {"query": search_query},
        "content": result or "知识库中没有检索到足够相关的信息。",
    }


async def _run_general_agent(query: str) -> dict[str, Any]:
    model = get_model(settings.DEFAULT_MODEL)
    response = await model.ainvoke(
        [
            SystemMessage(content="You are a helpful general assistant."),
            HumanMessage(content=query),
        ]
    )
    return {
        "agent": "general_agent",
        "status": "success",
        "content": str(response.content),
    }


async def executor_node(state: MultiAgentState) -> dict[str, Any]:
    query = state["user_query"]
    agent_outputs = dict(state.get("agent_outputs", {}))
    trace = list(state.get("trace", []))

    for step in state.get("plan", []):
        agent_name = step["agent"]
        started_at = time.perf_counter()

        if agent_name == "oa_agent":
            output = await _run_oa_agent(query)
        elif agent_name == "rag_agent":
            output = await _run_rag_agent(query, agent_outputs)
        else:
            output = await _run_general_agent(query)

        agent_outputs[agent_name] = output
        trace = _append_trace(state | {"trace": trace}, agent_name, step["task"], query, output, started_at)

    return {"agent_outputs": agent_outputs, "trace": trace}


async def final_node(state: MultiAgentState) -> dict[str, Any]:
    started_at = time.perf_counter()
    query = state["user_query"]
    agent_outputs = state.get("agent_outputs", {})
    model = get_model(settings.DEFAULT_MODEL)

    response = await model.ainvoke(
        [
            SystemMessage(
                content=(
                    "You are a final response agent. Summarize specialist agent outputs into "
                    "a clear answer for the user. Do not invent internal company facts. "
                    "If information is missing, say what is missing."
                )
            ),
            HumanMessage(
                content=(
                    f"用户问题：{query}\n\n"
                    f"子 Agent 输出：\n{json.dumps(agent_outputs, ensure_ascii=False, default=str)}"
                )
            ),
        ]
    )
    final_answer = str(response.content)
    trace = _append_trace(state, "final_agent", "summarize_outputs", agent_outputs, final_answer, started_at)
    return {"final_answer": final_answer, "trace": trace}


async def critic_node(state: MultiAgentState) -> dict[str, Any]:
    started_at = time.perf_counter()
    query = state["user_query"]
    final_answer = state.get("final_answer", "")
    agent_outputs = state.get("agent_outputs", {})
    issues: list[str] = []

    if not final_answer.strip():
        issues.append("最终答案为空。")
    if _contains_any(query, OA_KEYWORDS) and "oa_agent" not in agent_outputs:
        issues.append("问题包含 OA 信息需求，但没有执行 oa_agent。")
    if _contains_any(query, RAG_KEYWORDS) and "rag_agent" not in agent_outputs:
        issues.append("问题包含知识库需求，但没有执行 rag_agent。")
    if any(output.get("status") == "need_more_info" for output in agent_outputs.values()):
        issues.append("缺少执行查询所需的关键信息。")

    # CoT 回答校验层：忠实度 / 覆盖 /（可选）LLM 核查；未启用时返回通过、不改变行为
    evidence_text = json.dumps(agent_outputs, ensure_ascii=False, default=str)
    verify_model = get_model(settings.DEFAULT_MODEL) if settings.COT_VERIFY_USE_LLM else None
    verify = await verify_answer(
        query,
        final_answer,
        evidence_text=evidence_text,
        model=verify_model,
    )
    issues.extend(verify.issues)

    passed = not issues
    retry_count = state.get("retry_count", 0)
    if not passed and settings.ENABLE_COT and settings.COT_ENABLE_VERIFIER:
        retry_count += 1

    critic_result = {
        "passed": passed,
        "issues": issues,
        "score": verify.score,
    }
    trace = _append_trace(state, "critic_agent", "validate_answer", final_answer, critic_result, started_at)
    return {
        "critic_result": critic_result,
        "retry_count": retry_count,
        "trace": trace,
        "messages": [AIMessage(content=final_answer)],
    }


def should_finish(state: MultiAgentState) -> Literal["retry", "done"]:
    """校验未启用时始终结束；启用且未通过且未超重试上限时回到 planner 重规划。"""
    if not (settings.ENABLE_COT and settings.COT_ENABLE_VERIFIER):
        return "done"
    critic_result = state.get("critic_result", {})
    if critic_result.get("passed", True):
        return "done"
    if state.get("retry_count", 0) > settings.COT_VERIFY_MAX_RETRY:
        return "done"
    return "retry"


collaborative_graph = StateGraph(MultiAgentState)
collaborative_graph.add_node("planner", planner_node)
collaborative_graph.add_node("executor", executor_node)
collaborative_graph.add_node("final", final_node)
collaborative_graph.add_node("critic", critic_node)

collaborative_graph.set_entry_point("planner")
collaborative_graph.add_edge("planner", "executor")
collaborative_graph.add_edge("executor", "final")
collaborative_graph.add_edge("final", "critic")
collaborative_graph.add_conditional_edges("critic", should_finish, {"retry": "planner", "done": END})

collaborative_agent = collaborative_graph.compile(checkpointer=MemorySaver())
collaborative_agent.name = "collaborative_agent"
