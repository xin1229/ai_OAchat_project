"""可复用的对话上下文压缩工具。

策略：裁剪（滑动窗口）+ 可选 LLM 摘要 + RemoveMessage 持久化压缩。

设计原则（对齐 PROJECT_INSTRUCT）：
- 小函数、可单测：count_tokens / safe_cut_index / summarize_messages / compact_state。
- 保留 fallback：tiktoken 缺失回退字符估算；摘要 LLM 失败则放弃本轮压缩，保证链路可用。
- 不拆散 AIMessage(tool_calls) 与 ToolMessage 配对：保留窗口必须以 HumanMessage 开头。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig

from app.ai.llm import get_model
from app.core.config import Settings, settings as default_settings

logger = logging.getLogger(__name__)

# 每条消息的固定结构性开销（role/分隔符等）的粗略 token 估计
_PER_MESSAGE_TOKEN_OVERHEAD = 4
# 非 tiktoken 路径下，按字符估算 token 的近似系数（中英文混合的折中值）
_CHARS_PER_TOKEN = 3


def _message_text(message: BaseMessage) -> str:
    """提取消息的纯文本内容，兼容字符串与多模态 list 结构。"""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _approx_tokens(text: str) -> int:
    """字符级近似 token 估算，作为 tiktoken 不可用时的 fallback。"""
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)


def count_tokens(messages: list[BaseMessage], model_name: str) -> int:
    """估算消息列表的 token 总数。

    OpenAI 模型使用 tiktoken 精确编码；其它模型或 tiktoken 缺失时回退字符估算。
    """
    encoder = None
    try:
        import tiktoken

        try:
            encoder = tiktoken.encoding_for_model(model_name)
        except (KeyError, ValueError):
            encoder = tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 - tiktoken 未安装或加载失败均回退
        encoder = None

    total = 0
    for message in messages:
        text = _message_text(message)
        if encoder is not None:
            try:
                total += len(encoder.encode(text))
            except Exception:  # noqa: BLE001
                total += _approx_tokens(text)
        else:
            total += _approx_tokens(text)
        total += _PER_MESSAGE_TOKEN_OVERHEAD
    return total


def safe_cut_index(
    messages: list[BaseMessage],
    keep_recent_tokens: int,
    keep_recent_messages: int,
    model_name: str,
) -> int:
    """返回切分点 cut：messages[:cut] 为待压缩旧消息，messages[cut:] 为保留窗口。

    约束：
    - 保留窗口 token 不少于 keep_recent_tokens，且条数不少于 keep_recent_messages。
    - 保留窗口必须以 HumanMessage 开头，避免把 AIMessage(tool_calls) 与其 ToolMessage 拆开。
    - 绝不删除最后一条消息（当前轮正在处理的输入）。
    - 无法安全切分时返回 0（不压缩）。
    """
    n = len(messages)
    if n <= keep_recent_messages:
        return 0

    # 从尾部累计，直到同时满足 token 与条数下限，得到候选起点
    recent_tokens = 0
    recent_count = 0
    candidate = n
    for idx in range(n - 1, -1, -1):
        recent_tokens += count_tokens([messages[idx]], model_name)
        recent_count += 1
        candidate = idx
        if recent_tokens >= keep_recent_tokens and recent_count >= keep_recent_messages:
            break

    # 将起点继续向前推，直到落在 HumanMessage 上，保证窗口干净
    cut = candidate
    while cut > 0 and not isinstance(messages[cut], HumanMessage):
        cut -= 1

    # cut==0 表示没有可安全移除的旧消息
    return cut


async def summarize_messages(
    old_messages: list[BaseMessage],
    prev_summary: str,
    model_name: str,
) -> str:
    """把旧消息（与已有摘要合并）压缩成一段简明的中文对话摘要。

    失败时抛出异常，由调用方决定是否放弃本轮压缩。
    """
    model = get_model(model_name)

    transcript_lines: list[str] = []
    for message in old_messages:
        role = message.type  # human / ai / tool / system
        text = _message_text(message).strip()
        if text:
            transcript_lines.append(f"[{role}] {text}")
    transcript = "\n".join(transcript_lines)

    system_prompt = (
        "你是对话历史压缩助手。请把【已有摘要】与【新增对话】融合成一份更新后的摘要。\n"
        "要求：\n"
        "1. 用简体中文，保留关键事实、用户意图、已确认结论、待办与未决问题。\n"
        "2. 丢弃寒暄与冗余过程，但不得编造未出现的信息。\n"
        "3. 保留涉及的人名、部门、数字、文件名等具体实体。\n"
        "4. 只输出更新后的摘要正文，不要解释、不要加标题。"
    )
    user_prompt = (
        f"已有摘要：\n{prev_summary or '（无）'}\n\n"
        f"新增对话：\n{transcript or '（无）'}"
    )

    response = await model.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content).strip()


def inject_summary(system_content: str, summary: str) -> str:
    """把历史摘要拼接到系统提示中，供 wrap_model 使用。"""
    if not summary or not summary.strip():
        return system_content
    summary_block = (
        "\n\n[历史对话摘要 - 仅供参考的早期上下文]\n"
        f"{summary.strip()}\n"
        "[历史对话摘要结束]"
    )
    return system_content + summary_block


async def compact_state(
    state: dict[str, Any],
    config: RunnableConfig,
    *,
    settings: Settings = default_settings,
) -> dict[str, Any]:
    """LangGraph 入口压缩节点逻辑。

    返回 {"summary": ..., "messages": [RemoveMessage(...), ...]}，由 checkpointer 持久化。
    不需要压缩时返回 {}（no-op）。
    """
    if not settings.ENABLE_CONTEXT_COMPACTION:
        return {}

    messages: list[BaseMessage] = state.get("messages", [])
    if len(messages) <= settings.CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES:
        return {}

    configurable = config.get("configurable", {}) if config else {}
    model_name = configurable.get("model", settings.DEFAULT_MODEL)

    total_tokens = count_tokens(messages, model_name)
    if total_tokens <= settings.CONTEXT_COMPACTION_MAX_TOKENS:
        return {}

    cut = safe_cut_index(
        messages,
        keep_recent_tokens=settings.CONTEXT_COMPACTION_KEEP_RECENT_TOKENS,
        keep_recent_messages=settings.CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES,
        model_name=model_name,
    )
    if cut <= 0:
        return {}

    old_messages = messages[:cut]
    removals = [RemoveMessage(id=m.id) for m in old_messages if getattr(m, "id", None)]
    if not removals:
        return {}

    prev_summary = state.get("summary", "")

    if settings.ENABLE_HISTORY_SUMMARY:
        summary_model = settings.CONTEXT_SUMMARY_MODEL or settings.DEFAULT_MODEL
        try:
            new_summary = await summarize_messages(old_messages, prev_summary, summary_model)
        except Exception:  # noqa: BLE001 - 摘要失败则放弃压缩，保证链路可用
            logger.exception("History summarization failed, skip compaction this turn")
            return {}
        logger.debug(
            "Context compaction: removed=%d total_tokens=%d -> summarized",
            len(removals),
            total_tokens,
        )
        return {"summary": new_summary, "messages": removals}

    # 仅裁剪模式：直接移除旧消息，不生成摘要
    logger.debug(
        "Context compaction (trim only): removed=%d total_tokens=%d",
        len(removals),
        total_tokens,
    )
    return {"messages": removals}
