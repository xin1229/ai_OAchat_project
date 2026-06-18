"""
LangGraph 核心【单智能体 + 工具调用】完整实现
"""


from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableSerializable, RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from app.ai.agent.context_compaction import compact_state, inject_summary
from app.ai.agent import agent_metrics
from app.ai.agent.loop_guard import (
    build_loop_fallback_message,
    is_repeating_tool_call,
)
from app.ai.agent.prompt import OA_ASSISTANT_INSTRUCTIONS
from app.ai.llm import get_model, settings
from app.ai.tools.mcp_tools import get_user_info, get_user_department, search_handbook

from langchain_core.globals import set_debug
from langchain_core.globals import set_verbose
set_debug(True)
set_verbose(False)
# 开启双层调试日志配置（LangChain 框架日志 + Python 全局标准日志），用于精准排查 LangChain 生态（含 LangGraph）代码执行过程中的问题，同时灵活控制日志输出的详细程度


import logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(filename)s[line:%(lineno)d] - %(funcName)s() - %(message)s')
# 作用于整个 Python 程序（包括 LangChain 非专属代码、自定义业务代码、其他第三方库），用于统一日志输出格式和级别


class AgentState(MessagesState):
    """State of the agent."""
    # MessagesState就是一个只存「对话消息列表」的容器，messages字段按顺序存储「用户提问、AI 回答、工具调用结果」等所有对话内容。
    # AgentState,给基础的消息状态起一个「业务专属的名字」
    summary: str  # 压缩后的历史摘要，由 compact 节点写入，wrap_model 注入系统提示

tools = [get_user_info, get_user_department, search_handbook]
# 让 AI 从「纯文本回答」升级为「能调用真实业务接口查询数据」



# 给原始 LLM「绑定工具 + 添加系统提示词」，封装成可直接调用的执行器
def wrap_model(model: BaseChatModel) -> RunnableSerializable[AgentState, AIMessage]:
    model = model.bind_tools(tools)     # 给 LLM「绑定工具列表」
    preprocessor = RunnableLambda(
        lambda state: [
            SystemMessage(
                content=inject_summary(
                    OA_ASSISTANT_INSTRUCTIONS, state.get("summary", "")
                )
            )
        ]
        + state["messages"],
        name="StateModifier",
    )           # 创建一个「消息预处理执行器」，作用是：在调用 LLM 之前，自动把「系统提示词（含历史摘要）」和「对话消息列表」拼接在一起。
    return preprocessor | model  # 输出是AIMessage


async def call_model(state: AgentState, config: RunnableConfig) -> AgentState:
    """This node is to call llm model"""
    if settings.ENABLE_AGENT_METRICS:
        agent_metrics.increment("rounds_total")
    m = get_model(config["configurable"].get("model", settings.DEFAULT_MODEL))   # 根据配置加载对应的 LLM 模型
    model_runnable = wrap_model(m)                              # 调用上面的包装器，生成带工具 + 提示词的 LLM 执行器
    response = await model_runnable.ainvoke(state, config)      # 异步调用 LLM，传入状态和配置，获取 AI 的回答
    return {"messages": [response]}                             # 「把 AI 的回答添加到消息列表的末尾」，完成状态的更新。


def pending_tool_calls(state: AgentState) -> Literal["tools", "loop_fallback", "done"]:
    # 条件判断函数
    # 读取当前状态中「最后一条消息」（即 AI 的回答），判断 AI 是否「要求调用工具」
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):     # 如果最后一条消息不是 AI 的回答，抛出类型错误
        raise TypeError(f"Expected AIMessage, got {type(last_message)}")
    if last_message.tool_calls:
        # 防死循环：模型反复发出同一个工具调用时短路到降级节点
        if settings.AGENT_ENABLE_LOOP_GUARD and is_repeating_tool_call(
            state,
            settings.AGENT_LOOP_GUARD_WINDOW,
            settings.AGENT_LOOP_GUARD_MAX_REPEATS,
        ):
            return "loop_fallback"
        return "tools"
    return "done"


async def loop_fallback_node(state: AgentState) -> AgentState:
    """检测到重复工具调用死循环时，写入降级回答并计数，结束本轮。"""
    agent_metrics.increment("loop_short_circuits")
    return {"messages": [build_loop_fallback_message()]}




# 入口压缩节点：仅在一轮对话开始时运行一次，超阈值时摘要旧消息并 RemoveMessage 持久化压缩。
# 打 skip_stream 标签，避免 compact 节点输出被当作 token 推送给前端。
compact_node = RunnableLambda(compact_state, name="CompactHistory").with_config(
    tags=["skip_stream"]
)

agent = StateGraph(AgentState)
agent.add_node("compact", compact_node)
agent.add_node("model", call_model)
agent.add_node("tools", ToolNode(tools = tools))
agent.add_node("loop_fallback", loop_fallback_node)
# tools节点：绑定 LangGraph 预构建的ToolNode，传入工具列表 → 开箱即用，自动执行工具调用、返回工具结果，无需手动编写工具执行逻辑，这是 LangGraph 的核心优势之一。

agent.set_entry_point("compact")
agent.add_edge("compact", "model")
agent.add_edge("tools", "model")
agent.add_edge("loop_fallback", END)

agent.add_conditional_edges(
    "model",
    pending_tool_calls,
    {"tools": "tools", "loop_fallback": "loop_fallback", "done": END},
)

oa_assistant = agent.compile(
    checkpointer=MemorySaver(),
    # MemorySaver() 作为 checkpointer，能在程序运行期间保存对话状态和工作流执行状态，确保 OA 助手具备「上下文记忆能力」，而非每一轮对话都完全独立、丢失历史信息。
)
oa_assistant.name = "oa_assistant"



