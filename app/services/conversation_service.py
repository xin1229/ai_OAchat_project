"""Shared conversation orchestration for text and voice entrypoints."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.ai.agent import agent_metrics
from app.ai.agent.agents import DEFAULT_AGENT, get_agent
from app.ai.agent.router import route
from app.api.schema.chatSchema import ChatMessage, UserInput
from app.core.config import settings
from app.utils.chat_utils import langchain_to_chat_message

logger = logging.getLogger(__name__)

async def resolve_agent(user_input: UserInput) -> tuple[str, CompiledStateGraph]:
    """Resolve the target agent.

    When ``settings.ENABLE_ROUTER`` is on, auto-route the request to one of the
    simple/collaborative/supervisor agents (ignoring the incoming ``agent_id``).
    Otherwise fall back to the legacy ``agent_id`` based dispatch.
    """
    if settings.ENABLE_ROUTER:
        decision = await route(user_input.message, user_input.agent_config)
        return decision.agent_id, get_agent(decision.agent_id)
    agent_id = user_input.agent_id or DEFAULT_AGENT
    return agent_id, get_agent(agent_id)


async def build_agent_kwargs(
    user_input: UserInput, agent: CompiledStateGraph
) -> tuple[dict[str, Any], UUID]:
    """Build LangGraph invocation kwargs and allocate a run id."""
    run_id = uuid4()
    thread_id = user_input.thread_id or str(uuid4())
    configurable = {"thread_id": thread_id, "model": settings.DEFAULT_MODEL}

    if user_input.agent_config:
        overlap = configurable.keys() & user_input.agent_config.keys()
        if overlap:
            raise HTTPException(
                status_code=422,
                detail=f"agent_config contains reserved keys: {overlap}",
            )
    configurable.update(user_input.agent_config)

    config = RunnableConfig(
        configurable=configurable,
        run_id=run_id,
        recursion_limit=settings.AGENT_RECURSION_LIMIT,
    )
    state = await agent.aget_state(config=config)
    interrupted_tasks = [
        task for task in state.tasks if hasattr(task, "interrupts") and task.interrupts
    ]

    if interrupted_tasks:
        agent_input: Command | dict[str, Any] = Command(resume=user_input.message)
    else:
        agent_input = {"messages": [HumanMessage(content=user_input.message)]}

    return {"input": agent_input, "config": config}, run_id


async def invoke_conversation(user_input: UserInput) -> ChatMessage:
    """Invoke the configured agent and return the final chat message."""
    agent_id, agent = await resolve_agent(user_input)
    kwargs, run_id = await build_agent_kwargs(user_input, agent)

    if settings.ENABLE_AGENT_METRICS:
        agent_metrics.increment("tasks_total")
    try:
        response_events = await agent.ainvoke(**kwargs, stream_mode=["updates", "values"])
        response_type, response = response_events[-1]
        if response_type == "values":
            output = langchain_to_chat_message(response["messages"][-1])
        elif response_type == "updates" and "__interrupt__" in response:
            output = langchain_to_chat_message(
                AIMessage(content=response["__interrupt__"][0].value)
            )
        else:
            raise ValueError(f"Unexpected response type: {response_type}")
        output.run_id = str(run_id)
        if settings.ENABLE_AGENT_METRICS:
            agent_metrics.increment("tasks_completed")
        return output
    except HTTPException:
        raise
    except GraphRecursionError as exc:
        aborts = agent_metrics.increment("recursion_aborts")
        logger.warning(
            "Conversation hit recursion limit (count=%s): %s", aborts, exc
        )
        output = langchain_to_chat_message(
            AIMessage(
                content=(
                    "抱歉，我在处理这个问题时尝试了过多步骤仍未得到结果，已自动停止以避免死循环。"
                    "请尝试把问题描述得更具体一些，或拆分成更小的问题再问我。"
                )
            )
        )
        output.run_id = str(run_id)
        return output
    except Exception as exc:
        logger.error("Conversation invoke failed: %s", exc)
        raise HTTPException(status_code=500, detail="Unexpected error") from exc
