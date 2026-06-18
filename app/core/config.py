"""
config settings
"""
from pydantic_settings import BaseSettings,SettingsConfigDict
from dotenv import find_dotenv


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=find_dotenv(),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        validate_default=False,
    )

    APP_NAME: str = "AI ChatKit"
    DEBUG: bool = True
    DATABASE_URL: str = "mysql+asyncmy://root:root123*@127.0.0.1:3306/ai_chatkit_db?charset=utf8mb4"
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_RECYCLE: int = 1800
    DB_POOL_PRE_PING: bool = True
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEV: bool = True

    DEEPSEEK_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    DASHSCOPE_API_KEY: str | None = None
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_AUDIO_TIMEOUT_SEC: float = 120.0
    OLLAMA_BASE_URL: str = "http://localhost:11434"  # Ollama 服务地址
    OLLAMA_MODEL: str | None = None

    DEFAULT_MODEL: str = "qwen-turbo"

    # 对话上下文压缩（裁剪 + LLM 摘要 + RemoveMessage 持久化）
    ENABLE_CONTEXT_COMPACTION: bool = True  # 总开关，关闭后历史不做任何压缩
    CONTEXT_COMPACTION_MAX_TOKENS: int = 3000  # 历史 token 超过该阈值才触发压缩
    CONTEXT_COMPACTION_KEEP_RECENT_TOKENS: int = 1500  # 压缩时尾部保留的近期窗口 token
    CONTEXT_COMPACTION_KEEP_RECENT_MESSAGES: int = 4  # 至少保留的近期消息条数（token 不可用时兜底）
    ENABLE_HISTORY_SUMMARY: bool = True  # True=旧消息生成 LLM 摘要；False=仅裁剪不摘要
    CONTEXT_SUMMARY_MODEL: str | None = None  # 摘要模型，None 时回退到 DEFAULT_MODEL

    # Agent 防死循环（递归硬上限 + 重复工具调用短路守卫）
    AGENT_RECURSION_LIMIT: int = 10  # LangGraph 单轮最大节点步数，超过即抛 GraphRecursionError
    AGENT_ENABLE_LOOP_GUARD: bool = True  # 总开关：检测到重复工具调用时短路并降级回答
    AGENT_LOOP_GUARD_WINDOW: int = 6  # 扫描最近多少条 AIMessage 的 tool_calls
    AGENT_LOOP_GUARD_MAX_REPEATS: int = 2  # 同一 (工具名, 参数) 出现 >= 该值即判定死循环

    # 工具调用统一契约（结构化结果 + 输入校验），用于提升工具成功率/任务完成率
    ENABLE_STRUCTURED_TOOL_RESULT: bool = True  # True=工具统一返回 {status,data,message}，异常收敛为 error
    ENABLE_AGENT_METRICS: bool = True  # True=记录工具/任务/轮数计数，供离线评测与自检
    RAG_HANDBOOK_TOOL_K: int = 3  # search_handbook 工具返回的片段数
    RAG_HANDBOOK_TOOL_USE_POSTPROCESS: bool = True  # search_handbook 复用过滤/去重/重排后处理

    # CoT 结构化推理链（任务规划 Plan / 工具调用 Trace / 证据聚合 Evidence / 回答校验 Verifier）
    ENABLE_COT: bool = False  # 总开关，关闭时完全保持现有链路行为
    COT_ENABLE_LLM_PLAN: bool = False  # Plan 层用 LLM 分解多步计划（默认关，用启发式规划）
    COT_ENABLE_EVIDENCE_PROMPT: bool = True  # 普通 RAG 链路改用带来源/分数的证据 prompt
    COT_ENABLE_VERIFIER: bool = False  # 启用回答校验（忠实度/覆盖/引用核查）
    COT_VERIFY_USE_LLM: bool = False  # 校验时调用 LLM 做忠实度判定（默认关，仅启发式）
    COT_VERIFY_MAX_RETRY: int = 1  # 协作链路校验失败的最大重规划次数

    # 分层路由 Router（规则初筛 + LLM 精判，把问题分流到简单层/协作层/监督层）
    ENABLE_ROUTER: bool = True  # 总开关，关闭时回退到按 agent_id 直接分发的旧行为
    ROUTER_USE_LLM: bool = True  # 规则模棱两可时是否调用 LLM 精判（关闭则仅用规则）
    ROUTER_LLM_MODEL: str | None = None  # 路由精判模型，None 时回退到 DEFAULT_MODEL
    ROUTER_FALLBACK_AGENT: str = "general-agent"  # 规则与 LLM 都无法判定时的兜底 agent


    EMBEDDING_MODEL: str = "bge-m3"  # 与 Ollama 模型名一致
    VOICE_ASR_MODEL: str = "gpt-4o-mini-transcribe"
    VOICE_ASR_LANGUAGE: str | None = None
    VOICE_TTS_MODEL: str = "gpt-4o-mini-tts"
    VOICE_TTS_VOICE: str = "alloy"
    VOICE_TTS_FORMAT: str = "mp3"

    CHROMA_PATH: str = "./chroma_data"  # 向量数据本地存储路径

    # RAG 语义切分（基于 embedding 的相关性断点切分；不可用时回退规则切分）
    SEMANTIC_CHUNK_SIZE: int = 500  # 单个 chunk 的字符数硬上限，超过即强制断开
    SEMANTIC_CHUNK_OVERLAP: int = 0  # 相邻 chunk 的重叠字符数（>0 时保留尾部上下文）
    SEMANTIC_MIN_CHUNK_SIZE: int = 120  # 语义断点切分允许的最小 chunk 长度，低于此值不在断点处切
    SEMANTIC_BREAKPOINT_PERCENTILE: float = 80  # 语义距离分位阈值，越大切得越少/块越大（如 90~95）
    SEMANTIC_WINDOW_SIZE: int = 2  # 计算语义距离时左右窗口包含的语义单元数，越大越平滑
    SEMANTIC_MAX_UNIT_SIZE: int = 180  # 预切分阶段单个语义单元的最大字符数
    # 语义切分不可用时的规则切分兜底参数
    RECURSIVE_CHUNK_SIZE: int = 300  # 规则切分单块字符数
    RECURSIVE_CHUNK_OVERLAP: int = 30  # 规则切分块间重叠字符数

    # RAG 检索后处理：相似度过滤 + 去重 + 重排
    RAG_FETCH_K: int = 20  # 过滤/去重/重排前的粗召回数量
    RAG_ENABLE_SIMILARITY_FILTER: bool = True  # 按余弦距离过滤弱相关片段
    RAG_SIMILARITY_DISTANCE_THRESHOLD: float = 0.6  # 余弦距离上限，越小越严格（仅保留 distance <= 阈值）
    RAG_ENABLE_DEDUP: bool = True  # 去除近重复片段
    RAG_DEDUP_SIMILARITY_THRESHOLD: float = 0.9  # 文本 Jaccard 相似度 >= 阈值视为重复
    RAG_ENABLE_RERANK: bool = False  # 是否启用 cross-encoder 重排（需额外模型，默认关闭）
    RAG_RERANK_MODEL: str = "BAAI/bge-reranker-base"  # 重排模型名（sentence-transformers CrossEncoder）

    def is_dev(self):
        return self.DEV



settings = Settings()
