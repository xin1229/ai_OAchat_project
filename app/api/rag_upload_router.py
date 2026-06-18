"""
文档上传专用接口：支持上传PDF/TXT/MD/Word文件，自动解析并入库到Chroma向量库
"""
import tempfile
import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.ai.rag.rag_service import upload_file_to_chroma

# 创建路由，前缀/rag，标签RAG文档上传
rag_upload_router = APIRouter(prefix="/rag", tags=["【RAG文档管理】- 文档上传/入库"])


# 核心接口：单文件上传并入库
@rag_upload_router.post("/upload-file", summary="上传文档并自动向量化入库")
async def upload_and_store_document(file: UploadFile = File(...)):
    """
    上传文档到向量库，支持格式：pdf、txt、md、docx
    :param file: 上传的文件对象
    :return: 上传成功提示
    """
    # 读取上传内容字节并校验文件大小（限制10MB）
    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无法读取上传文件：{e}")

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件大小超过限制，最大支持10MB")

    # 校验文件格式
    allowed_extensions = [".pdf", ".txt", ".md", ".docx"]
    file_ext = os.path.splitext(file.filename)[-1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"不支持该文件格式，仅支持：{allowed_extensions}")

    try:
        # 创建临时文件保存上传内容
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name

        # 解析文件+分片+入库
        await upload_file_to_chroma(file_path=temp_file_path, file_name=file.filename)

        return {
            "status": "success",
            "message": f"文档 {file.filename} 上传并入库成功！",
            "file_name": file.filename,
            "file_type": file_ext
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件上传失败：{str(e)}")


# 查看入库文档数量
@rag_upload_router.get("/count-docs", summary="查看向量库中已入库的文档分片总数")
async def count_documents():
    from app.ai.rag.chromaClient import hand_book_vector_store
    count = hand_book_vector_store._collection.count()
    return {"status": "success", "document_chunk_count": count}


# 清空向量库
@rag_upload_router.delete("/clear-docs", summary="清空向量库中所有文档数据（谨慎操作）")
async def clear_all_documents():
    from app.ai.rag.chromaClient import hand_book_vector_store
    hand_book_vector_store._collection.delete(where={})
    return {"status": "success", "message": "向量库已清空所有数据"}