"""LangGraph wrapper for the Data Analysis Agent tools."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnableSerializable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.ai.agent.context_compaction import compact_state, inject_summary
from app.ai.agent import agent_metrics
from app.ai.agent.loop_guard import (
    build_loop_fallback_message,
    is_repeating_tool_call,
)
from app.ai.llm import get_model
from app.ai.tools.data_analysis_tools import data_analysis_tools
from app.core.config import settings


class DataAnalysisAgentState(MessagesState):
    """Message state for spreadsheet/CSV analysis."""

    summary: str  # 压缩后的历史摘要，由 compact 节点写入


instructions = """
You are a Data Analysis Agent for uploaded Excel/CSV files.

Available workflow:
1. table_schema_inspect(file_id)
2. sql_generate(file_id, question)
3. sql_execute(file_id, sql, max_rows)
4. chart_generate(query_result, chart_hint, enable_chart)
5. markdown_report_generate(file_id, question, sql_info, query_result, chart)

Rules:
- Use only DuckDB SELECT SQL.
- Never invent columns; inspect schema first.
- If config provides a file_id, use that file_id for all tools.
- Return the final answer as Markdown with SQL, key findings, and chart config if available.
"""


def wrap_model(model: BaseChatModel, file_id: str | None) -> RunnableSerializable:
    model = model.bind_tools(data_analysis_tools)
    file_hint = f"\nCurrent file_id: {file_id}" if file_id else "\nNo file_id was provided."
    preprocessor = RunnableLambda(
        lambda state: [
            SystemMessage(
                content=inject_summary(instructions + file_hint, state.get("summary", ""))
            )
        ]
        + state["messages"],
        name="DataAnalysisStateModifier",
    )
    return preprocessor | model


async def call_model(
    state: DataAnalysisAgentState,
    config: RunnableConfig,
) -> DataAnalysisAgentState:
    if settings.ENABLE_AGENT_METRICS:
        agent_metrics.increment("rounds_total")
    configurable = config.get("configurable", {})
    model = get_model(configurable.get("model", settings.DEFAULT_MODEL))
    runnable = wrap_model(model, configurable.get("file_id"))
    response = await runnable.ainvoke(state, config)
    return {"messages": [response]}


def pending_tool_calls(
    state: DataAnalysisAgentState,
) -> Literal["tools", "loop_fallback", "done"]:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):
        raise TypeError(f"Expected AIMessage, got {type(last_message)}")
    if last_message.tool_calls:
        if settings.AGENT_ENABLE_LOOP_GUARD and is_repeating_tool_call(
            state,
            settings.AGENT_LOOP_GUARD_WINDOW,
            settings.AGENT_LOOP_GUARD_MAX_REPEATS,
        ):
            return "loop_fallback"
        return "tools"
    return "done"


async def loop_fallback_node(
    state: DataAnalysisAgentState,
) -> DataAnalysisAgentState:
    """检测到重复工具调用死循环时，写入降级回答并计数，结束本轮。"""
    agent_metrics.increment("loop_short_circuits")
    return {"messages": [build_loop_fallback_message()]}


compact_node = RunnableLambda(compact_state, name="CompactHistory").with_config(
    tags=["skip_stream"]
)

agent = StateGraph(DataAnalysisAgentState)
agent.add_node("compact", compact_node)
agent.add_node("model", call_model)
agent.add_node("tools", ToolNode(tools=data_analysis_tools))
agent.add_node("loop_fallback", loop_fallback_node)
agent.set_entry_point("compact")
agent.add_edge("compact", "model")
agent.add_edge("tools", "model")
agent.add_edge("loop_fallback", END)
agent.add_conditional_edges(
    "model",
    pending_tool_calls,
    {"tools": "tools", "loop_fallback": "loop_fallback", "done": END},
)

data_analysis_agent = agent.compile(checkpointer=MemorySaver())
data_analysis_agent.name = "data_analysis_agent"
