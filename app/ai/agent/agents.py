"""
LangGraph AI 代理「统一注册 / 管理 / 分发」核心层
"""

from dataclasses import dataclass
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.ai.agent.oa_assistant import oa_assistant
from app.ai.agent.simple_agents import general_agent, oa_agent, rag_agent

DEFAULT_AGENT = 'oa-assistant'

class AgentInfo(BaseModel):
    # BaseModel 用于AgentInfo，因为要向前端返回数据，需要校验和序列化
    """Info about an available agent.
    用于向前端返回「系统中所有可用的智能代理信息」，是纯「展示层」模型，无业务逻辑。"""
    key: str = Field( description="Agent key.", examples=["oa-assistant"])
    description: str = Field( description="Description of the agent.",examples=["A oa assistant for company"])

@dataclass
# dataclass 用于快速创建一个 「纯数据载体类」，作用是：自动帮你生成类的构造方法 (__init__)、打印方法 (__repr__)、比较方法 (__eq__)，无需手动编写，极大简化代码量
# dataclass 用于Agent，因为只是内部封装「描述 + 工作流」，不需要校验 / 序列化，轻量优先
class Agent:
    description:str
    graph:CompiledStateGraph

agents:dict[str, Agent] = {
    "oa-assistant": Agent(description="A oa intelligent assistant.", graph=oa_assistant),
    "oa-agent": Agent(description="Simple OA query agent (employee/department).", graph=oa_agent),
    "rag-agent": Agent(description="Simple knowledge-base/handbook QA agent.", graph=rag_agent),
    "general-agent": Agent(description="Simple general-purpose assistant.", graph=general_agent),
}


def _load_optional_agent(agent_id: str) -> Agent:
    if agent_id == "muti-agent-supervisor":
        from app.ai.agent.multi_agent import supervisor_agent

        return Agent(
            description="A supervisor for multi-agent assistant.",
            graph=supervisor_agent,
        )
    if agent_id == "collaborative-agent":
        from app.ai.agent.collaborative_agent import collaborative_agent

        return Agent(
            description="A planner-executor-critic collaborative assistant.",
            graph=collaborative_agent,
        )
    if agent_id == "data-analysis-agent":
        from app.ai.agent.data_analysis_agent import data_analysis_agent

        return Agent(
            description="Analyze uploaded Excel/CSV files with DuckDB SQL and Markdown reports.",
            graph=data_analysis_agent,
        )
    raise KeyError(agent_id)

# 通过 agent_id 获取可执行工作流
def get_agent(agent_id: str) -> CompiledStateGraph:
    if agent_id not in agents:
        agents[agent_id] = _load_optional_agent(agent_id)
    return agents[agent_id].graph

def get_all_agent_info() -> list[AgentInfo]:
    return [
        AgentInfo(key=agent_id, description=agent.description) for agent_id, agent in agents.items()
    ]
