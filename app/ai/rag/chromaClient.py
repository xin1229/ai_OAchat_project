"""
搭建了一个「本地持久化的手册类知识库」
基于 Chroma 向量数据库（本地持久化存储）和 Ollama 嵌入模型，创建 / 加载一个名为handbook（手册 / 指南）的 LangChain 兼容向量存储实例
"""
import chromadb         # Chroma 向量数据库的核心库，用于创建本地持久化客户端并配置数据库参数
from chromadb import Settings
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from app.core.config import settings

client = chromadb.PersistentClient(path=settings.CHROMA_PATH,settings=Settings(anonymized_telemetry=False))
# 创建一个 Chroma 的本地持久化客户端实例，这是连接「你的代码」和「本地磁盘向量数据」的核心入口
# settings=Settings(anonymized_telemetry=False)：Chroma 的运行配置,关闭 Chroma 的「匿名遥测」功能，禁止 Chroma 向官方发送你的使用数据；

embeddings = OllamaEmbeddings(
    model=settings.EMBEDDING_MODEL,
    base_url=settings.OLLAMA_BASE_URL,
    temperature=0.0,
)


# 创建最终的 LangChain 兼容 Chroma 向量存储实例
hand_book_vector_store = Chroma(
    collection_name="handbook",
    persist_directory=settings.CHROMA_PATH,  # 所有属于handbook集合的向量数据，都会保存在这个路径下，方便单独备份 / 迁移
    embedding_function=embeddings,           # 绑定我们前面创建的嵌入模型实例
    client=client,                           # 绑定我们前面创建的 Chroma 持久化客户端
    create_collection_if_not_exists=True,    # 如果名为handbook的集合不存在，就自动创建；如果已经存在，就直接加载；
    collection_metadata={"hnsw:space": "cosine"},  # hnsw:space: cosine 时，Chroma 返回的distances永远是「余弦距离」，不是余弦相似度
)
