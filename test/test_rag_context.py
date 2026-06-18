"""RAG 检索后处理（相似度过滤 / 去重 / 重排）单元测试。

运行方式：
    pytest -q test_rag_context.py
或：
    python3 test_rag_context.py
"""

from __future__ import annotations

from langchain_core.documents import Document

from app.ai.rag import rag_service as rs


def _doc(text: str, distance: float | None = None) -> Document:
    meta: dict = {}
    if distance is not None:
        meta["similarity"] = distance
    return Document(page_content=text, metadata=meta)


def test_jaccard_similarity_bounds():
    assert rs._jaccard_similarity("请假流程", "请假流程") == 1.0
    assert rs._jaccard_similarity("请假流程", "报销制度") < 0.3
    assert rs._jaccard_similarity("", "任意") == 0.0


def test_filter_by_similarity_keeps_close_drops_far():
    docs = [_doc("a", 0.2), _doc("b", 0.5), _doc("c", 0.9)]
    kept = rs.filter_by_similarity(docs, max_distance=0.6)
    texts = [d.page_content for d in kept]
    assert texts == ["a", "b"]


def test_filter_by_similarity_keeps_docs_without_distance():
    docs = [_doc("a"), _doc("b")]  # 无 distance（fallback 检索）
    kept = rs.filter_by_similarity(docs, max_distance=0.1)
    assert len(kept) == 2


def test_filter_by_similarity_safeguard_keeps_best_one():
    docs = [_doc("a", 0.8), _doc("b", 0.9)]  # 全部超阈值
    kept = rs.filter_by_similarity(docs, max_distance=0.5)
    assert len(kept) == 1
    assert kept[0].page_content == "a"  # 保留最相关的一条


def test_dedup_removes_exact_duplicates():
    docs = [_doc("公司请假需提前一天申请。", 0.1), _doc("公司请假需提前一天申请。", 0.2)]
    unique = rs.dedup_documents(docs, jaccard_threshold=0.9)
    assert len(unique) == 1
    assert unique[0].metadata.get("similarity") == 0.1  # 保留靠前的一条


def test_dedup_removes_near_duplicates():
    docs = [
        _doc("员工报销需在月底前提交发票和申请单。", 0.1),
        _doc("员工报销需要在月底之前提交发票和申请单。", 0.2),
        _doc("年假每年共有十天。", 0.3),
    ]
    unique = rs.dedup_documents(docs, jaccard_threshold=0.8)
    contents = [d.page_content for d in unique]
    assert len(unique) == 2
    assert "年假每年共有十天。" in contents


def test_dedup_keeps_distinct_docs():
    docs = [_doc("请假制度说明。", 0.1), _doc("报销制度说明。", 0.2)]
    unique = rs.dedup_documents(docs, jaccard_threshold=0.9)
    assert len(unique) == 2


def test_rerank_uses_scores_and_truncates():
    docs = [_doc("低分", 0.1), _doc("高分", 0.2), _doc("中分", 0.3)]

    class _FakeReranker:
        def predict(self, pairs):
            # 让第二条得分最高、第一条最低
            return [0.1, 0.9, 0.5]

    original = rs._load_reranker
    rs._load_reranker = lambda model_name: _FakeReranker()
    try:
        ranked = rs.rerank_documents("q", docs, top_n=2)
    finally:
        rs._load_reranker = original

    assert [d.page_content for d in ranked] == ["高分", "中分"]
    assert ranked[0].metadata.get("rerank_score") == 0.9


def test_rerank_fallback_on_failure_keeps_order():
    docs = [_doc("a", 0.1), _doc("b", 0.2)]

    def _boom(model_name):
        raise RuntimeError("reranker not installed")

    original = rs._load_reranker
    rs._load_reranker = _boom
    try:
        ranked = rs.rerank_documents("q", docs, top_n=0)
    finally:
        rs._load_reranker = original

    assert [d.page_content for d in ranked] == ["a", "b"]  # 保持原向量顺序


def test_rerank_empty_input():
    assert rs.rerank_documents("q", [], top_n=3) == []


def _run_all_without_pytest():
    import types

    passed, failed = 0, 0
    for name, fn in dict(globals()).items():
        if not (name.startswith("test_") and isinstance(fn, types.FunctionType)):
            continue
        try:
            fn()
            print(f"PASS {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {name}: {exc!r}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    raise SystemExit(_run_all_without_pytest())
