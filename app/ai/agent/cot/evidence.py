"""证据聚合 Evidence 层：把 RAG 文档与工具结果归一为带来源/分数的证据。

并提供带编号与来源的证据 prompt 构造（替代丢失来源信息的 ``build_rag_prompt``），
使回答可引用、可核查，便于 Verifier 与前端展示。
"""

from __future__ import annotations

from typing import Any

from app.ai.agent.cot.schema import Evidence


def _relevance_score(metadata: dict[str, Any]) -> float | None:
    """把检索元数据归一为「越大越相关」的分数。

    优先用 rerank_score；否则用余弦距离 similarity 反向换算为相关度 (1 - distance)。
    """
    if not isinstance(metadata, dict):
        return None
    if metadata.get("rerank_score") is not None:
        try:
            return round(float(metadata["rerank_score"]), 4)
        except (TypeError, ValueError):
            return None
    distance = metadata.get("similarity")
    if distance is None:
        return None
    try:
        relevance = 1.0 - float(distance)
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(1.0, relevance)), 4)


def evidence_from_documents(docs: list[Any]) -> list[Evidence]:
    """把 RAG ``Document`` 列表归一为 ``Evidence`` 列表。"""
    evidences: list[Evidence] = []
    for rank, doc in enumerate(docs, start=1):
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("file_name") or metadata.get("source") or "unknown"
        evidences.append(
            Evidence(
                rank=rank,
                source=str(source),
                content=getattr(doc, "page_content", str(doc)),
                score=_relevance_score(metadata),
                metadata=dict(metadata) if isinstance(metadata, dict) else {},
            )
        )
    return evidences


def evidence_from_tool_result(
    tool_name: str, result: Any, rank: int = 1
) -> Evidence | None:
    """把工具结构化结果（{status,data,message}）归一为一条证据。"""
    if isinstance(result, dict) and result.get("status") in {
        "not_found",
        "need_more_info",
        "error",
    }:
        return None
    if isinstance(result, dict) and "data" in result:
        content = result.get("data")
    else:
        content = result
    if content in (None, "", [], {}):
        return None
    return Evidence(
        rank=rank,
        source=tool_name,
        content=str(content),
        score=None,
        metadata={"tool": tool_name},
    )


def evidence_to_text(evidences: list[Evidence]) -> str:
    """把证据列表渲染为带编号/来源/分数的纯文本块。"""
    blocks: list[str] = []
    for ev in evidences:
        score = "N/A" if ev.score is None else f"{ev.score:.3f}"
        blocks.append(
            f"[证据 #{ev.rank}] (来源: {ev.source}, 相关度: {score})\n{ev.content}"
        )
    return "\n\n".join(blocks)


def build_evidence_prompt(query: str, evidences: list[Evidence]) -> str:
    """构造带来源/分数的证据 prompt，要求模型仅依据证据作答并标注引用。"""
    if not evidences:
        return (
            f"知识库未检索到与问题相关的证据，请如实告知信息不足，不要编造。\n\n"
            f"用户问题：{query}"
        )
    context = evidence_to_text(evidences)
    return (
        "请基于以下带编号的证据回答用户问题。要求：\n"
        "1. 仅使用证据中的信息，不要编造；\n"
        "2. 在关键结论后用 [证据 #序号] 标注依据；\n"
        "3. 若证据不足以回答，请明确说明缺少哪些信息。\n\n"
        f"证据：\n{context}\n\n"
        f"用户问题：{query}"
    )
