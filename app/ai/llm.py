
"""
基于「枚举管理 + 映射表 + 单例缓存」封装了一个统一的模型工厂函数 get_model()，实现「传入枚举模型名 → 自动实例化对应厂商的 LLM 对象」的能力
"""

from functools import cache
from typing import TypeAlias   # 用于给「多个联合类型」起一个简洁的别名，提升代码可读性。
from langchain_community.chat_models import FakeListChatModel
# from langchain_ollama import ChatOllama
# from langchain_deepseek import ChatDeepSeek
from app.core.config import settings

from app.ai.models import (
    AllModelEnum,
    DeepseekModelName,
    FakeModelName,
    OllamaModelName,
    OpenAIModelName,
    TongYiModelName,
) # 所有模型名都用枚举类定义，这是生产级项目的强制规范

_MODEL_TABLE = {
    OpenAIModelName.GPT_4O_MINI.value: "gpt-4o-mini",
    OpenAIModelName.GPT_4O.value: "gpt-4o",
    DeepseekModelName.DEEPSEEK_CHAT.value: "deepseek-chat",
    OllamaModelName.OLLAMA_GENERIC.value: "ollama",
    FakeModelName.FAKE.value: "fake",
    TongYiModelName.QWEN_TURBO.value: "qwen-turbo",
} # "业务枚举名" 与 "厂商真实 API 模型名" 的映射关系表（用枚举的 value 作为 key，支持传入字符串）


class FakeToolModel(FakeListChatModel):
    def __init__(self, responses: list[str]):
        super().__init__(responses=responses)

    def bind_tools(self, tools):
        return self

ModelT: TypeAlias = (
    object | FakeToolModel
)

@cache
# get_model() 基于传入的枚举值 → 返回对应厂商的LLM对象（OpenAI/通义千问/测试假模型）
def get_model(model_name: AllModelEnum, /) -> ModelT:
    api_model_name = _MODEL_TABLE.get(model_name)
    if not api_model_name:
        print('这里的debug是',model_name)
        raise ValueError(f"Unsupported model: {model_name}")

    if model_name in [item.value for item in OpenAIModelName]:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=api_model_name, temperature=0.5, streaming=True)

    if model_name in [item.value for item in FakeModelName]:
        return FakeToolModel(responses=["This is a test response from the fake model."])

    if model_name in [item.value for item in TongYiModelName]:
        from langchain_community.chat_models import ChatTongyi
        return ChatTongyi(
            model=api_model_name,
            temperature=0.5,
            streaming=True,
            dashscope_api_key=settings.DASHSCOPE_API_KEY,
        )


