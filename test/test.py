# 检查当前项目 embeddings 产生的向量维度
# from app.ai.rag.chromaClient import embeddings
# vec = embeddings.embed_documents(["银行的定义是什么"])
# print("vec len:", len(vec[0]))

# from app.ai.rag.chromaClient import hand_book_vector_store, embeddings
# from pprint import pprint

# q = "银行的定义是什么"
# vec = embeddings.embed_documents([q])
# col = hand_book_vector_store._collection
# res = col.query(query_embeddings=vec, n_results=5, include=["documents","metadatas","distances"])
# pprint(res)


# from pprint import pprint
# from app.ai.rag.chromaClient import hand_book_vector_store
# col = hand_book_vector_store._collection
# print("count:", col.count())
# pprint(col.peek())  



# res = col.get()
# docs = res.get("documents")
# print("raw documents field type:", type(docs))
# # 如果是 list-of-lists，打印内层长度
# if isinstance(docs, list) and docs and isinstance(docs[0], list):
#     print("len(docs[0]) =", len(docs[0]))
# else:
#     print("len(docs) =", len(docs))
# pprint(list(res.keys()))


from app.ai.rag.rag_service import inspect_embedding_consistency
print(inspect_embedding_consistency("银行的定义是什么", sample_k=3))