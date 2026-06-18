"""
RAG 核心服务：文档向量化入库 + 检索增强生成
"""
import os
import logging
import math
import re
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.ai.rag.chromaClient import hand_book_vector_store, embeddings  # # 项目向量库+向量模型
from app.core.config import settings

logger = logging.getLogger(__name__)
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader


# ===== 【第二部分：文档入库链路】(文件 → 文本 → 分片 → 向量库) 共3个函数 =====

def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算两个 embedding 向量的余弦相似度。"""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _percentile(values: list[float], percentile: float) -> float:
    """不依赖 numpy 的简单分位数计算，用于动态寻找语义断点阈值。"""
    if not values:
        return 0.0

    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * percentile / 100
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)

    if lower_index == upper_index:
        return sorted_values[int(rank)]

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    return lower_value + (upper_value - lower_value) * (rank - lower_index)


def _split_text_to_semantic_units(text: str, max_unit_size: int | None = None) -> list[str]:
    """
    先把原文按自然边界切成较小语义单元。
    这些单元仍保持原文顺序，后续只决定在哪里合并/断开。
    """
    if max_unit_size is None:
        max_unit_size = settings.SEMANTIC_MAX_UNIT_SIZE
    rough_units = re.split(r"(?<=[。！？!?；;])\s*|\n{2,}|\n", text)
    units: list[str] = []

    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_unit_size,
        chunk_overlap=0,
        separators=["，", "、", "：", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    for unit in rough_units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) <= max_unit_size:
            units.append(unit)
            continue

        units.extend(
            sub_unit.strip()
            for sub_unit in fallback_splitter.split_text(unit)
            if sub_unit.strip()
        )

    return units


def _build_boundary_windows(units: list[str], window_size: int) -> list[tuple[str, str]]:
    """为每个相邻边界构造左右窗口，窗口比单句更稳定。"""
    windows = []
    for index in range(len(units) - 1):
        left = "".join(units[max(0, index - window_size + 1): index + 1])
        right = "".join(units[index + 1: index + 1 + window_size])
        windows.append((left, right))
    return windows


def semantic_split_documents(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_size: int | None = None,
    breakpoint_percentile: float | None = None,
    window_size: int | None = None,
    max_unit_size: int | None = None,
) -> list[Document]:
    """
    基于 embedding 的语义相关切分。

    逻辑：
    1. 按句子/段落切成小语义单元；
    2. 用 embedding 比较相邻窗口的语义距离；
    3. 距离处于高分位，说明主题变化明显，在这里断开；
    4. 始终保持原文顺序，不做跨段重排。

    各参数默认值取自 settings（SEMANTIC_*），传参可覆盖以便单测/调参。
    """
    if chunk_size is None:
        chunk_size = settings.SEMANTIC_CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.SEMANTIC_CHUNK_OVERLAP
    if min_chunk_size is None:
        min_chunk_size = settings.SEMANTIC_MIN_CHUNK_SIZE
    if breakpoint_percentile is None:
        breakpoint_percentile = settings.SEMANTIC_BREAKPOINT_PERCENTILE
    if window_size is None:
        window_size = settings.SEMANTIC_WINDOW_SIZE
    if max_unit_size is None:
        max_unit_size = settings.SEMANTIC_MAX_UNIT_SIZE

    units = _split_text_to_semantic_units(text, max_unit_size=max_unit_size)
    units = [unit.strip() for unit in units if unit.strip()]

    if len(units) <= 1:
        return [Document(page_content=unit) for unit in units]

    boundary_windows = _build_boundary_windows(units, window_size=window_size)
    window_texts = [window_text for pair in boundary_windows for window_text in pair]
    window_vectors = embeddings.embed_documents(window_texts)

    distances = []
    for index in range(0, len(window_vectors), 2):
        similarity = _cosine_similarity(window_vectors[index], window_vectors[index + 1])
        distances.append(1 - similarity)

    breakpoint_threshold = _percentile(distances, breakpoint_percentile)
    chunks: list[str] = []
    current_units: list[str] = []

    for index, unit in enumerate(units):
        current_units.append(unit)
        current_text = "".join(current_units).strip()
        should_split_by_size = len(current_text) >= chunk_size
        should_split_by_semantics = (
            index < len(distances)
            and distances[index] >= breakpoint_threshold
            and len(current_text) >= min_chunk_size
        )

        if should_split_by_size or should_split_by_semantics:
            chunks.append(current_text)
            if chunk_overlap > 0:
                overlap_text = current_text[-chunk_overlap:]
                current_units = [overlap_text] if overlap_text else []
            else:
                current_units = []

    tail_text = "".join(current_units).strip()
    if tail_text:
        chunks.append(tail_text)

    return [Document(page_content=chunk) for chunk in chunks if len(chunk.strip()) > 20]


def recursive_split_documents(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[Document]:
    """
     将长文本分片为小文档块
     :param text: 原始文本
     :param chunk_size: 每个分片最大长度（默认取 settings.RECURSIVE_CHUNK_SIZE）
     :param chunk_overlap: 分片重叠长度（默认取 settings.RECURSIVE_CHUNK_OVERLAP）
    :return: 分片后的 Document 列表
    """
    if chunk_size is None:
        chunk_size = settings.RECURSIVE_CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.RECURSIVE_CHUNK_OVERLAP
    chinese_separators = [
        "\n\n",  # 段落分隔（最高优先级，优先按段落切，保证语义完整）
        "\n",    # 换行分隔
        "一、", "二、", "三、", "四、", "五、", # 一级标题分隔
        "1.", "2.", "3.", "4.", "5.",           # 二级数字标题分隔
        "1.1", "1.2", "2.1", "2.2",             # 三级层级标题分隔
        "。", "！", "？",                       # 中文句末标点（保证一句话完整）
        "，", "、", ";", "：",                  # 中文句中标点
        " "                                     # 空格
    ]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=chinese_separators,
        length_function=len,
        is_separator_regex=False        # ✅ 关闭正则，精准匹配分隔符
    )
    chunks = text_splitter.split_text(text)
     # 过滤空分片/空白字符分片
    chunks = [chunk.strip() for chunk in chunks if chunk.strip() and len(chunk.strip()) > 20]
    return [Document(page_content=chunk) for chunk in chunks]


# 1. 文档分片（解决长文本向量失真问题）
def split_documents(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[Document]:
    """
    默认使用语义相关切分；如果 embedding 服务不可用，则回退到原来的规则切分。
    chunk_size/chunk_overlap 为 None 时由 settings.SEMANTIC_* 决定。
    """
    try:
        return semantic_split_documents(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception:
        logger.exception("semantic split failed, falling back to recursive character split")
        return recursive_split_documents(text=text)

# 2. 解析文件为纯文本（必加）【多格式文件解析函数】
def load_file_to_text(file_path: str) -> str:
    """
    解析本地文件为纯文本，自动适配文件格式
    支持：.pdf .txt .md .docx
    """
    file_ext = os.path.splitext(file_path)[-1].lower()
    loader = None

    if file_ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif file_ext in [".txt", ".md"]:
        loader = TextLoader(file_path, encoding="utf-8")
    elif file_ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"暂不支持该文件格式: {file_ext}，仅支持pdf/txt/md/docx")

    # 解析文件并拼接所有页面文本
    doc_pages = loader.load()
    full_text = "\n\n".join([page.page_content.strip() for page in doc_pages])
    return full_text


# 3. 文档向量化入库
async def add_documents_to_chroma(text: str, metadata: dict = None):
    """
    将文本分片后入库到 Chroma 向量库
    :param text: 待入库的文本内容
    :param metadata: 文档元数据（如来源、标题等）
    """
    docs = split_documents(text)
    # 补充元数据（可选）
    if metadata:
        for doc in docs:
            doc.metadata = metadata
    # 入库（同步方法，若需异步可封装为 async）
    hand_book_vector_store.add_documents(documents=docs)


# 4. 上传文件→解析→入库 一站式处理（路由调用的就是这个）
async def upload_file_to_chroma(file_path: str, file_name: str):
    """
    核心入库函数，被rag_upload_router.py调用
    :param file_path: 文件临时路径
    :param file_name: 上传的文件名
    """
    # 第一步：解析文件为纯文本
    text_content = load_file_to_text(file_path)
    # 第二步：补充元数据（方便后续检索筛选）
    metadata = {
        "file_name": file_name,
        "file_type": os.path.splitext(file_name)[-1].lower(),
        "upload_time": os.path.getctime(file_path)
    }
    # 第三步：入库 → 调用add_documents_to_chroma()完成分片+向量化+入库
    await add_documents_to_chroma(text=text_content, metadata=metadata)
    # 第四步：删除临时文件，释放磁盘空间
    if os.path.exists(file_path):
        os.remove(file_path)




# ===== 【第三部分：问答检索链路】(提问 → 向量检索 → 构建提示词) 共2个核心函数 =====

# 1. 相似性检索（RAG 核心：根据问题找相关文档）
def _vector_search(query: str, k: int) -> list[Document]:
    """底层向量检索：优先用项目 embeddings 直接查询，失败回退 similarity_search。

    返回的 Document 在 metadata["similarity"] 中携带余弦距离（越小越相似）。
    """
    col = hand_book_vector_store._collection
    try:
        logger.debug(f"embedding service input query: {query!r}")
        query_vec = embeddings.embed_documents([query])
        if not query_vec or not isinstance(query_vec, list):
            raise ValueError("embeddings returned invalid vector")
        logger.debug(f"embedding vector length: {len(query_vec[0])}, sample: {query_vec[0][:5]}")

        # col.query(query_embeddings=向量列表, ...) → 【传向量查询】,入参是已经生成好的向量值
        query_res = col.query(query_embeddings=query_vec, n_results=k, include=["documents", "metadatas", "distances"])
        docs = []
        docs_list = query_res.get("documents", [[]])[0]
        metas_list = query_res.get("metadatas", [[]])[0]
        dists_list = query_res.get("distances", [[]])[0]
        # distance 【相似度距离值】,数值越小，代表「用户问题」和「知识库文本」的语义相似度越高

        for doc_text, meta, distance in zip(docs_list, metas_list, dists_list):
            d = Document(page_content=doc_text)
            try:
                d.metadata = meta
                d.metadata["similarity"] = round(distance, 4)
            except Exception as e:
                logger.warning(f"parse metadata failed: {str(e)}")
                d.metadata = {"similarity": round(distance, 4)}
            docs.append(d)

        # 按余弦距离升序排序（距离越小=相似度越高，标准答案排前面）
        docs = sorted(docs, key=lambda x: x.metadata.get("similarity", 999), reverse=False)
        logger.debug(f"_vector_search: query={query!r}, k={k}, returned={len(docs)} chunks via query_embeddings")
        return docs
    except Exception:
        logger.exception("Failed to query with project embeddings, falling back to similarity_search")

    # 回退：使用 hand_book_vector_store.similarity_search（注意可能触发 Chroma 内部嵌入）
    try:
        hand_book_vector_store._embedding_function = embeddings
        relevant_docs = hand_book_vector_store.similarity_search(query=query, k=k)
        logger.debug(f"_vector_search (fallback): query={query!r}, k={k}, returned={len(relevant_docs)} chunks")
        return relevant_docs
    except Exception:
        logger.exception("Failed to retrieve relevant documents via fallback similarity_search")
        return []


def _normalize_text(text: str) -> str:
    """去除多余空白并小写化，用于文本去重比较。"""
    return re.sub(r"\s+", "", text).lower()


def _token_set(text: str) -> set[str]:
    """粗略 token 集合：英文按词、中文按字，用于 Jaccard 相似度。"""
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return set(tokens)


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """两段文本的 Jaccard token 相似度，范围 0~1。"""
    set_a = _token_set(text_a)
    set_b = _token_set(text_b)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def filter_by_similarity(docs: list[Document], max_distance: float) -> list[Document]:
    """按余弦距离过滤弱相关片段，仅保留 distance <= max_distance 的文档。

    - 没有 distance 信息的文档（如 fallback 检索）一律保留。
    - 若全部被过滤掉但原本非空，保留最相关的一条，避免误删导致 RAG 完全失效。
    """
    if not docs:
        return docs

    kept: list[Document] = []
    for doc in docs:
        distance = doc.metadata.get("similarity") if isinstance(doc.metadata, dict) else None
        if distance is None or distance <= max_distance:
            kept.append(doc)

    if not kept:
        logger.debug("filter_by_similarity removed all docs, keep best-1 as safeguard")
        return docs[:1]
    return kept


def dedup_documents(docs: list[Document], jaccard_threshold: float) -> list[Document]:
    """去除近重复片段，保留排序靠前（更相关）的那条。"""
    if not docs:
        return docs

    unique: list[Document] = []
    seen_norm: list[str] = []
    for doc in docs:
        norm = _normalize_text(doc.page_content)
        if not norm:
            continue
        is_dup = False
        for kept_norm, kept_doc in zip(seen_norm, unique):
            if norm == kept_norm:
                is_dup = True
                break
            if _jaccard_similarity(doc.page_content, kept_doc.page_content) >= jaccard_threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(doc)
            seen_norm.append(norm)
    return unique


@lru_cache(maxsize=2)
def _load_reranker(model_name: str):
    """懒加载 cross-encoder 重排模型（缓存）。未安装依赖时抛出异常由调用方兜底。"""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_documents(query: str, docs: list[Document], top_n: int = 0) -> list[Document]:
    """用 cross-encoder 对候选片段重排，失败时保持原有向量排序（不降级质量）。"""
    if not docs:
        return docs
    try:
        reranker = _load_reranker(settings.RAG_RERANK_MODEL)
        pairs = [(query, doc.page_content) for doc in docs]
        scores = reranker.predict(pairs)
        order = sorted(range(len(docs)), key=lambda i: float(scores[i]), reverse=True)
        ranked: list[Document] = []
        for i in order:
            if isinstance(docs[i].metadata, dict):
                docs[i].metadata["rerank_score"] = round(float(scores[i]), 4)
            ranked.append(docs[i])
        logger.debug("rerank_documents: reranked %d chunks via %s", len(docs), settings.RAG_RERANK_MODEL)
        return ranked[:top_n] if top_n else ranked
    except Exception:
        logger.exception("Rerank failed, fallback to original vector order")
        return docs[:top_n] if top_n else docs


def retrieve_relevant_documents(query: str, k: int = 3) -> list[Document]:
    """
    根据用户问题检索相关文档，并做检索后处理：相似度过滤 -> 去重 -> 重排。
    :param query: 用户输入的问题
    :param k: 最终返回的文档数量
    :return: 相关文档列表
    """
    need_postprocess = (
        settings.RAG_ENABLE_SIMILARITY_FILTER
        or settings.RAG_ENABLE_DEDUP
        or settings.RAG_ENABLE_RERANK
    )
    fetch_k = max(k, settings.RAG_FETCH_K) if need_postprocess else k

    docs = _vector_search(query, fetch_k)
    if not docs:
        return []

    if settings.RAG_ENABLE_SIMILARITY_FILTER:
        docs = filter_by_similarity(docs, settings.RAG_SIMILARITY_DISTANCE_THRESHOLD)
    if settings.RAG_ENABLE_DEDUP:
        docs = dedup_documents(docs, settings.RAG_DEDUP_SIMILARITY_THRESHOLD)
    if settings.RAG_ENABLE_RERANK:
        docs = rerank_documents(query, docs, top_n=k)

    result = docs[:k]
    logger.debug(
        "retrieve_relevant_documents: query=%r k=%d fetch_k=%d returned=%d",
        query,
        k,
        fetch_k,
        len(result),
    )
    for i, doc in enumerate(result, start=1):
        preview = (doc.page_content[:300] + "...") if len(doc.page_content) > 300 else doc.page_content
        meta = getattr(doc, "metadata", {}) if hasattr(doc, "metadata") else {}
        logger.debug(f"chunk #{i}: preview={preview!r}, metadata={meta}")
    return result




# 4. 构建 RAG 提示词（将检索结果融入提示词）
def build_rag_prompt(query: str, relevant_docs: list[Document]) -> str:
    """
    构建带检索上下文的提示词
    """
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    prompt = f"""
    请基于以下上下文信息回答用户问题，仅使用上下文内容，不要编造信息。
    上下文：
    {context}

    用户问题：{query}
    """
    return prompt



# ===== 【第四部分：辅助诊断工具】=====

def inspect_embedding_consistency(query: str, sample_k: int = 10) -> dict:
    """
    诊断函数：对比查询向量与向量库中前 N 个向量的维度与余弦相似度，帮助定位是否存在 embedding 模型不一致或中文支持差的问题。

    返回结构示例：{
        "query_dim": 1024,
        "samples": [
            {"id": "...", "doc_preview": "...", "dim": 1024, "similarity": 0.12}
        ]
    }
    """
    col = hand_book_vector_store._collection
    result = {"query_dim": None, "samples": []}

    # 1) 计算 query 向量
    try:
        if hasattr(embeddings, "embed_query"):
            q_vec = embeddings.embed_query(query)
        else:
            q_vec = embeddings.embed_documents([query])[0]
    except Exception as e:
        logger.exception("failed to compute query embedding: %s", e)
        result["error"] = f"query embedding error: {e}"
        return result

    # 转为 list
    if hasattr(q_vec, "tolist"):
        try:
            q_vec = q_vec.tolist()
        except Exception:
            pass
    q_vec = list(q_vec) if isinstance(q_vec, (list, tuple)) else [float(q_vec)]
    result["query_dim"] = len(q_vec)

    # 2) 从 collection 中取若干样本向量
    try:
        # 注意: 某些 chroma 版本不接受 "ids" 作为 include 项，故此处只请求允许的字段
        col_res = col.get(include=["documents", "metadatas", "embeddings"], limit=sample_k)
    except TypeError:
        # 兼容不同 chroma 版本的参数名
        col_res = col.get(include=["documents", "metadatas", "embeddings"], n_results=sample_k)
    except Exception as e:
        logger.exception("failed to fetch collection samples: %s", e)
        result["error"] = f"collection get error: {e}"
        return result

    emb_list = col_res.get("embeddings", [[]])
    # ids 可能不会被返回（不同 chroma 版本行为不同），优先读取返回的 ids，否则用 None 占位
    ids = col_res.get("ids", None)
    docs = col_res.get("documents", [[]])

    # assemble lists (Chroma 返回格式可能是嵌套列表)
    if isinstance(emb_list, list) and len(emb_list) > 0 and isinstance(emb_list[0], list):
        emb_list = emb_list[0]
    if ids is None:
        ids = []
    elif isinstance(ids, list) and len(ids) > 0 and isinstance(ids[0], list):
        ids = ids[0]
    if isinstance(docs, list) and len(docs) > 0 and isinstance(docs[0], list):
        docs = docs[0]

    def cosine(a, b):
        # 计算余弦相似度
        if len(a) != len(b):
            return None
        sa = 0.0
        sb = 0.0
        dot = 0.0
        for x, y in zip(a, b):
            dot += (x * y)
            sa += x * x
            sb += y * y
        if sa == 0 or sb == 0:
            return None
        return dot / (math.sqrt(sa) * math.sqrt(sb))

    for idx, emb in enumerate(emb_list[:sample_k]):
        e = emb
        if hasattr(e, "tolist"):
            try:
                e = e.tolist()
            except Exception:
                pass
        e = list(e) if isinstance(e, (list, tuple)) else [float(e)]

        sim = None
        try:
            sim = cosine(q_vec, e)
        except Exception:
            sim = None

        sample = {
            "id": ids[idx] if idx < len(ids) else None,
            "doc_preview": (docs[idx][:200] + '...') if idx < len(docs) and docs[idx] else None,
            "dim": len(e),
            "similarity": sim,
        }
        result["samples"].append(sample)

    logger.debug("inspect_embedding_consistency result: %s", result)
    return result


# ===== 【第四部分：知识库只读浏览】(统计 + 分页列举 chunk) =====

def _normalize_get_field(value: Any, default: Any = None) -> list:
    """Chroma .get() 返回的字段在不同版本可能是嵌套列表，统一拍平为一维 list。"""
    if value is None:
        return []
    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], list):
        return value[0]
    if isinstance(value, list):
        return value
    return [value]


def get_collection_stats() -> dict:
    """返回知识库整体统计：总 chunk 数 + 按来源(source)分组的 chunk 数。"""
    col = hand_book_vector_store._collection
    try:
        total = col.count()
    except Exception as e:  # noqa: BLE001
        logger.exception("failed to count collection: %s", e)
        return {"total": 0, "sources": [], "error": f"count error: {e}"}

    # 仅取 metadatas 以聚合来源，避免拉取全部文档正文造成开销
    try:
        res = col.get(include=["metadatas"])
    except Exception as e:  # noqa: BLE001
        logger.exception("failed to fetch metadatas: %s", e)
        return {"total": total, "sources": [], "error": f"get error: {e}"}

    metas = _normalize_get_field(res.get("metadatas"))
    source_counts: dict[str, int] = {}
    for meta in metas:
        source = "未知来源"
        if isinstance(meta, dict):
            source = str(meta.get("source") or meta.get("file_name") or "未知来源")
        source_counts[source] = source_counts.get(source, 0) + 1

    sources = sorted(
        ({"source": s, "count": c} for s, c in source_counts.items()),
        key=lambda x: x["count"],
        reverse=True,
    )
    return {"total": total, "sources": sources}


def list_collection_documents(
    source: str | None = None,
    limit: int = 50,
    offset: int = 0,
    preview_chars: int = 300,
) -> dict:
    """分页列举知识库中的 chunk（只读）。

    参数:
        source: 可选，按来源文件过滤
        limit: 每页数量（1-200）
        offset: 偏移量
        preview_chars: 正文预览截断长度（<=0 表示返回完整正文）
    返回:
        {total, count, offset, limit, items: [{id, source, preview, content_length, metadata}]}
    """
    col = hand_book_vector_store._collection
    safe_limit = max(1, min(int(limit), 200))
    safe_offset = max(0, int(offset))

    where = {"source": source} if source else None
    try:
        if where is not None:
            res = col.get(where=where, include=["documents", "metadatas"], limit=safe_limit, offset=safe_offset)
            total = col.count() if not source else len(_normalize_get_field(col.get(where=where, include=["metadatas"]).get("metadatas")))
        else:
            res = col.get(include=["documents", "metadatas"], limit=safe_limit, offset=safe_offset)
            total = col.count()
    except Exception as e:  # noqa: BLE001
        logger.exception("failed to list documents: %s", e)
        return {"total": 0, "count": 0, "offset": safe_offset, "limit": safe_limit, "items": [], "error": f"get error: {e}"}

    ids = _normalize_get_field(res.get("ids"))
    docs = _normalize_get_field(res.get("documents"))
    metas = _normalize_get_field(res.get("metadatas"))

    items: list[dict] = []
    for idx, content in enumerate(docs):
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        src = str(meta.get("source") or meta.get("file_name") or "未知来源")
        text = content or ""
        preview = text if preview_chars <= 0 else text[:preview_chars]
        items.append(
            {
                "id": ids[idx] if idx < len(ids) else None,
                "source": src,
                "preview": preview,
                "content_length": len(text),
                "metadata": meta,
            }
        )

    return {
        "total": total,
        "count": len(items),
        "offset": safe_offset,
        "limit": safe_limit,
        "items": items,
    }


