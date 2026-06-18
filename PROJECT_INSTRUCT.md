# Project Instruct

本文档用于说明 AI ChatKit Project 的开发协作约定、模块边界、RAG/Agent 设计和后续优化方向。它面向项目维护者、二次开发者和后续接手的协作者。

## 项目定位

本项目是一个面向企业内部知识问答与 OA 查询的 AI ChatKit，核心目标是：

```text
自然语言输入
-> Router 分层路由（规则初筛 + LLM 精判）选择目标 Agent
-> 由 Agent 及其工具完成 OA 查询、知识库检索或通用问答
-> 生成可信回答
```

当前项目不是单纯的聊天机器人，而是包含：

- 后端 API 服务
- Agent 调度层
- RAG 知识库
- 数据库访问层
- 语音能力
- 测评数据
- 前端演示 UI

## 开发原则

### 1. RAG 相关改动优先可评估

涉及以下内容时，必须考虑是否需要用 `eval/rag_eval_dataset.jsonl` 做前后对比：

- chunk 切分策略
- chunk_size / overlap 参数
- embedding 模型
- top_k
- 查询改写
- rerank
- prompt 模板
- Chroma 检索方式

推荐至少记录：

```text
Recall@1
Recall@3
Recall@5
MRR
失败样例
```

### 2. 保持原始问题与检索 query 分离

当前 RAG 检索由各 Agent 的 `search_handbook` 工具在运行时自行完成，服务层不再预注入 RAG 上下文。若后续在工具层或 RAG 服务层引入查询改写，原则仍是：

```text
检索可以使用 rewritten_query
回答必须保留 original user message
```

不要把改写后的 query 直接当作用户原问题传给最终回答模型，否则可能造成语义漂移。

### 3. RAG 入库策略要保留 fallback

当前 `split_documents()` 默认使用语义相关切分，但保留规则切分 fallback。

修改语义切分时，应保留类似机制：

```python
try:
    return semantic_split_documents(...)
except Exception:
    return recursive_split_documents(...)
```

原因：

- Ollama 可能未启动
- embedding 模型可能不存在
- 长文档 embedding 可能超时
- 入库链路不应因为优化模块失败而完全不可用

### 4. Agent 框架尽量小切口扩展

当前 Agent 注册入口：

```text
app/ai/agent/agents.py
```

默认 Agent：

```text
oa-assistant
```

已注册 Agent（简单层直接注册，其余懒加载）：

```text
oa-assistant / oa-agent / rag-agent / general-agent
muti-agent-supervisor
collaborative-agent
data-analysis-agent
```

路由入口：

```text
app/ai/agent/router.py
```

开启 `ENABLE_ROUTER` 后，请求的 `agent_id` 会被 Router 分派覆盖。新增简单层 Agent 优先放到 `app/ai/agent/simple_agents.py`，并在 `agents.py` 注册、在 `router.py` 的 `SIMPLE_AGENT_IDS` 映射。

如果只是优化 RAG 检索，优先改：

```text
app/ai/rag/rag_service.py
app/ai/tools/oa_tools.py 或 app/ai/tools/mcp_tools.py
```

如果是调整任务分派逻辑，改：

```text
app/ai/agent/router.py
```

不要轻易新增 Agent 节点，除非需要：

- 多步检索规划
- 检索失败重试
- 多查询生成
- 复杂工具编排
- 可解释 trace

### 5. 工具函数应保持可单测

新增逻辑尽量拆成小函数，例如：

```text
rule_route()
llm_route()
semantic_split_documents()
_cosine_similarity()
```

避免把复杂逻辑直接塞进 FastAPI 路由或 Agent prompt。

## 当前关键模块说明

### FastAPI 入口

```text
app/main.py
```

注册路由：

```text
/chat
/employee
/department
/rag
/voice
```

启动入口：

```text
app/run_sever.py
```

### 对话编排

```text
app/services/conversation_service.py
```

职责：

- 调用 Router 解析目标 Agent（`resolve_agent`，开启 `ENABLE_ROUTER` 时走路由）
- 构造 LangGraph 调用参数
- 调用 Agent 并返回最终消息

当前对话链路（已移除服务层 RAG 预注入）：

```text
message
-> resolve_agent(user_input)        # ENABLE_ROUTER 时调 route() 分派
-> build_agent_kwargs(user_input, agent)
-> agent（检索由 Agent 自带工具完成）
```

路由分层：

```text
简单任务        -> oa-agent / rag-agent / general-agent
复杂但流程明确 -> collaborative-agent
开放式探索     -> muti-agent-supervisor
```

路由实现位于 `app/ai/agent/router.py`：`rule_route()` 零成本初筛，仅在低置信且 `ROUTER_USE_LLM` 开启时调 `llm_route()` 精判，失败回退规则/`ROUTER_FALLBACK_AGENT`。

### RAG 服务

```text
app/ai/rag/rag_service.py
```

职责：

- 文件文本解析
- 语义切分
- 规则切分 fallback
- Chroma 入库
- 向量检索
- RAG prompt 构造
- embedding 一致性诊断

核心函数：

```text
load_file_to_text()
split_documents()
semantic_split_documents()
recursive_split_documents()
add_documents_to_chroma()
upload_file_to_chroma()
retrieve_relevant_documents()
build_rag_prompt()
inspect_embedding_consistency()
```

### Chroma 与 Embedding

```text
app/ai/rag/chromaClient.py
```

当前配置：

```text
collection_name = handbook
embedding model = bge-m3
embedding provider = Ollama
persist_directory = ./chroma_data
space = cosine
```

配置来源：

```text
app/core/config.py
```

### LLM 工厂

```text
app/ai/llm.py
```

职责：

- 根据 `settings.DEFAULT_MODEL` 选择模型供应商
- 统一返回 LangChain ChatModel

当前支持：

```text
OpenAI: gpt-4o-mini, gpt-4o
TongYi: qwen-turbo
Fake: fake
```

注意：`models.py` 中定义了 `deepseek-chat` 和 `ollama` 枚举，但 `llm.py` 当前未启用 DeepSeek/Ollama ChatModel 实例化逻辑。

### 数据库层

```text
app/db/database.py
app/db/models/
app/db/repository/
```

当前使用 SQLAlchemy async engine + SQLModel。

配置项：

```text
DATABASE_URL
DB_POOL_SIZE
DB_MAX_OVERFLOW
DB_POOL_RECYCLE
DB_POOL_PRE_PING
```

### 语音服务

```text
app/voice/asr_service.py
app/voice/tts_service.py
app/api/voice_routers.py
```

语音能力依赖 OpenAI 兼容 API：

```text
/audio/transcriptions
/chat/completions with audio output
```

## RAG 测评说明

测评集：

```text
eval/rag_eval_dataset.jsonl
```

字段：

```text
id: 样例编号
category: 主题分类
question: 用户问题
expected_source: 期望来源文件
expected_keywords: 判断命中的关键词
relevant_text: 理想召回原文片段
gold_answer: 参考答案
```

推荐命中判断：

```text
expected_keywords 中至少命中 2 个关键词
如果关键词数量 <= 2，则至少命中 1 个
```

推荐指标：

```text
Recall@1 = top1 是否包含正确片段
Recall@3 = top3 是否包含正确片段
Recall@5 = top5 是否包含正确片段
MRR = 第一个正确片段排名的倒数均值
```

Prompt 优化一般不直接提升 Recall/MRR，除非 prompt 包含查询改写或检索控制。Prompt 优化更适合观察：

```text
Answer Accuracy
Faithfulness
Context Utilization
Hallucination Rate
```

## 推荐实验分组

后续做 RAG 优化时，建议按以下分组：

```text
A. 规则切分 + 原始 query
B. 语义切分 + 原始 query
C. 语义切分 + LLM 查询改写
D. 语义切分 + LLM 查询改写 + top_k=5
E. 语义切分 + LLM 查询改写 + rerank
F. E + 强约束回答 prompt
```

需要注意：

```text
A-D 主要影响检索指标
F 主要影响最终回答质量指标
```

## 代码修改建议

### 新增配置时

优先加到：

```text
app/core/config.py
```

例如：

```python
ENABLE_QUERY_REWRITE: bool = True
RAG_TOP_K: int = 3
SEMANTIC_CHUNK_SIZE: int = 500
```

### 新增 RAG 功能时

优先放在：

```text
app/ai/rag/
```

如果是工具调用入口，再改：

```text
app/ai/tools/
```

如果是普通聊天预处理，再改：

```text
app/services/conversation_service.py
```

### 新增接口时

放在：

```text
app/api/*_routers.py
```

并在：

```text
app/main.py
```

注册 router。

## 已知风险与待优化点

### 1. resource 目录命名冲突

当前根目录有：

```text
resource/
```

它可能遮蔽 Python 标准库 `resource`。Chroma 某些版本内部会导入标准库 `resource`，因此可能报错：

```text
module 'resource' has no attribute 'getrlimit'
```

建议后续改名：

```text
resource/ -> resources/
```

### 2. 员工接口路径冲突

当前存在：

```text
GET /employee/get/{employee_id}
GET /employee/get/{employee_name}
```

FastAPI 路由可能发生匹配冲突。建议改为：

```text
GET /employee/id/{employee_id}
GET /employee/name/{employee_name}
```

### 3. 路由关键词与阈值调优

`rule_route()` 依赖 `app/ai/agent/cot/planner.py` 的 `OA_KEYWORDS` / `RAG_KEYWORDS`，以及 `router.py` 的 `COMPLEX_CUES` / `OPEN_ENDED_CUES`。新场景未被规则命中时会落到 LLM 精判（有成本），建议把高频词补进关键词表提升零成本命中率。注意这些关键词被 CoT planner 复用，修改时需兼顾两者。

### 4. 多 Agent 工具链路未统一查询改写

当前 RAG 检索由各 Agent 的 `search_handbook` 工具直接完成。若希望多 Agent 工具链路也享受查询改写，需要在工具层统一封装。

### 5. Chroma 清空接口风险

```text
DELETE /rag/clear-docs
```

会删除当前 collection 内数据。生产环境应增加鉴权或禁用。

## 推荐开发流程

```text
1. 明确本次修改影响范围：RAG、Agent、API、DB、Voice、UI
2. 阅读对应模块代码
3. 小切口实现，保留 fallback
4. 运行 py_compile 或对应测试
5. 如果影响 RAG，跑 eval 测评集
6. 记录指标前后对比
7. 更新 README.md 或 PROJECT_INSTRUCT.md
```

## 常用命令

启动后端：

```bash
python3 -m app.run_sever
```

语法检查：

```bash
python3 -m py_compile app/services/conversation_service.py app/ai/rag/rag_service.py
```

启动 Streamlit UI：

```bash
streamlit run rag_chat_ui.py
```

查看代码中的 RAG 相关引用：

```bash
rg -n "rag|RAG|embedding|Chroma|retrieve|split_documents|rewrite" app
```
