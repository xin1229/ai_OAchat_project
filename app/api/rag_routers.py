from fastapi import APIRouter
from app.ai.rag.rag_service import (
    add_documents_to_chroma,
    get_collection_stats,
    list_collection_documents,
)

rag_router = APIRouter(prefix="/rag", tags=["rag"])

@rag_router.post("/add-document")
async def add_document(text: str):
    await add_documents_to_chroma(text=text, metadata={"source": "manual"})
    return {"status": "success", "message": "文档已入库"}


@rag_router.get("/stats")
async def rag_stats():
    """知识库整体统计：总 chunk 数 + 按来源分组数量（只读）。"""
    return {"status": "success", "data": get_collection_stats()}


@rag_router.get("/documents")
async def rag_documents(
    source: str | None = None,
    limit: int = 50,
    offset: int = 0,
    preview_chars: int = 300,
):
    """分页列举知识库 chunk，可按来源过滤（只读）。"""
    data = list_collection_documents(
        source=source,
        limit=limit,
        offset=offset,
        preview_chars=preview_chars,
    )
    return {"status": "success", "data": data}