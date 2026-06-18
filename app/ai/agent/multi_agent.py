
"""
LangGraph 多智能体【监督者模式】核心实现 - 多 Agent 协作调度层
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from app.ai.llm import get_model, settings
from app.ai.agent.prompt import (
    GENERAL_AGENT_PROMPT,
    OA_AGENT_PROMPT,
    RAG_AGENT_PROMPT,
    SUPERVISOR_PROMPT,
)
from app.ai.tools.mcp_tools import get_user_info, get_user_department, search_handbook
from langgraph_supervisor.handoff import create_forward_message_tool
from dotenv import load_dotenv
load_dotenv()

from langchain_core.globals import set_debug
from langchain_core.globals import set_verbose

set_debug(True)
set_verbose(False)


model = get_model(settings.DEFAULT_MODEL)  # 调用你项目封装的get_model函数，加载项目全局统一的大语言模型，赋值给变量model

# OA 信息查询智能体
oa_agent = create_react_agent(
    model=model,
    prompt=OA_AGENT_PROMPT,
    tools=[get_user_info, get_user_department],
    name="oa_agent"
).with_config(tags=["skip_stream"])


# RAG 知识库问答智能体
rag_agent = create_react_agent(
    model=model,
    prompt=RAG_AGENT_PROMPT,
    tools=[search_handbook],
    name="rag_agent"
).with_config(tags=["skip_stream"])


# 通用问答智能体
general_agent = create_react_agent(
    model=model,
    prompt=GENERAL_AGENT_PROMPT,
    tools=[],
    name="general_agent"
).with_config(tags=["skip_stream"])


forwarding_tool = create_forward_message_tool("supervisor")
# create_forward_message_tool("supervisor") 创建一个「消息转发工具」，工具的唯一目标是：把用户的问题从「监督者」转发给「指定的子智能体」，并把子智能体的回答回传给监督者。


supervisor = create_supervisor(
    agents=[oa_agent, rag_agent, general_agent],        # 被监督的子智能体列表
    model=model,                                        # 给监督者绑定统一的大模型
    # full_history, full message record, last_message output of the last agent
    output_mode="last_message",                         # 监督者的返回模式 → 只返回「最后一个子智能体的回答结果」，不返回中间的调度过程、思考日志等冗余信息
    prompt=SUPERVISOR_PROMPT,                           # 监督者的核心决策规则

    add_handoff_back_messages=False,                    # 关闭「回传消息」
    parallel_tool_calls=False,                          # 禁止「并行调用工具」→ 一次只能调度一个子智能体
    tools=[forwarding_tool]

)


checkpointer = InMemorySaver() # InMemorySaver：LangGraph 的内存式检查点存储器,持久化会话状态,支持多轮对话,容错恢复
# 内存存储，项目重启后所有状态都会丢失，

supervisor_agent = supervisor.compile(checkpointer=checkpointer)
