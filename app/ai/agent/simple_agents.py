"""简单任务层的三个独立顶层 agent：oa-agent / rag-agent / general-agent。

复用 multi_agent.py 中的子 agent 定义（同一套提示词与工具），但在此构建为
可独立调用、可流式输出的顶层图（不带 skip_stream），供 Router 分流到「简单任务」时使用。
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from app.ai.agent.prompt import (
    GENERAL_AGENT_PROMPT,
    OA_AGENT_PROMPT,
    RAG_AGENT_PROMPT,
)
from app.ai.llm import get_model, settings
from app.ai.tools.mcp_tools import (
    get_user_department,
    get_user_info,
    search_handbook,
)

model = get_model(settings.DEFAULT_MODEL)


# OA 信息查询 agent：员工/部门/组织/联系方式
oa_agent = create_react_agent(
    model=model,
    prompt=OA_AGENT_PROMPT,
    tools=[get_user_info, get_user_department],
    name="oa_agent",
    checkpointer=MemorySaver(),
)

# RAG 知识库问答 agent：制度/手册/流程/知识库
rag_agent = create_react_agent(
    model=model,
    prompt=RAG_AGENT_PROMPT,
    tools=[search_handbook],
    name="rag_agent",
    checkpointer=MemorySaver(),
)

# 通用问答 agent：不需要 OA 数据库或知识库检索的普通问题
general_agent = create_react_agent(
    model=model,
    prompt=GENERAL_AGENT_PROMPT,
    tools=[],
    name="general_agent",
    checkpointer=MemorySaver(),
)
