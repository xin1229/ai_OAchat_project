"""
定义所有前端请求入参、后端响应出参的数据结构 + 校验规则 + 字段说明，是你之前看到的 /chat/invoke、/chat/stream 接口的入参 / 出参强依赖。
"""

from typing import Any, NotRequired, Literal
from typing_extensions import TypedDict

from pydantic import BaseModel,Field
from app.ai.agent.agents import DEFAULT_AGENT


class UserInput(BaseModel):
    """
    user chat input information
    定义 FastAPI 的/chat/invoke接口的请求体数据结构，是前端调用「同步对话接口」时，必须传入的参数规范。
    """
    message: str = Field(description="user input message")
    thread_id: str = Field(description="Thread ID is used for persistence and continuing multi-round conversations",
                           default=None)
    agent_id: str = Field(description="Agent ID",
                          default=DEFAULT_AGENT,
                          min_length=1,
                          )
    agent_config: dict[str, Any] = Field(
        description="Additional configuration to pass through to the agent",
        default={},
        examples=[{"spicy_level": 0.8}],
    )

class ToolCall(TypedDict):
    name: str
    """The name of the tool to be called."""
    args: dict[str, Any]
    """The arguments to the tool call."""
    id: str | None
    """An identifier associated with the tool call."""
    type: NotRequired[Literal["tool_call"]]


class ChatMessage(BaseModel):
    """ A message in a chat.
    /chat/stream接口流式返回的核心数据单元
    """

    type: Literal["human", "ai", "tool", "custom"] = Field(
        description="Role of the message.",
        examples=["human", "ai", "tool", "custom"],
    )
    content: str = Field(
        description="Content of the message.",
        examples=["Hello, world!"],
    )
    tool_calls: list[ToolCall] = Field(
        description="Tool calls in the message.",
        default=[],
    )       # 列表类型，元素是ToolCall → 存储 AI 代理的工具调用指令
    tool_call_id: str | None = Field(
        description="Tool call that this message is responding to.",
        default=None,
    )       # 可选字符串 → 关联「工具调用请求」的 ID，用于匹配「工具调用」和「工具返回结果」
    run_id: str | None = Field(
        description="Run ID of the message.",
        default=None,
    )
    response_metadata: dict[str, Any] = Field(
        description="Response metadata. For example: response headers, logprobs, token counts.",
        default={},
    )       # 可选字典 → 存储模型的元数据
    custom_data: dict[str, Any] = Field(
        description="Custom message data.",
        default={},
    )



class StreamInput(UserInput):
    """User input for streaming the agent's response.
    前端调用「异步流式对话接口」时的入参规范，是UserInput的子类。
    """

    stream_tokens: bool = Field(
        description="Whether to stream LLM tokens to the client.",
        default=True,
    )
