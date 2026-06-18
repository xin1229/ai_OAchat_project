# AI ChatKit Project

AI ChatKit Project 是一个基于 FastAPI、LangGraph、LangChain、Chroma 和本地/云端大模型能力构建的智能问答项目。当前项目主要包含：

- OA 员工/部门信息查询
- RAG 知识库问答
- 文档上传、解析、向量化入库
- 分层任务路由（规则初筛 + LLM 精判）
- 多 Agent 协作与 Supervisor 调度
- 语音转写、语音合成、语音问答接口
- Streamlit RAG 问答演示页面
- RAG 检索测评集

## 目录结构

```text
.
├── app/
│   ├── ai/
│   │   ├── agent/                 # LangGraph Agent、Router 路由、Supervisor、多 Agent 协作逻辑
│   │   ├── rag/                   # RAG 核心服务、Chroma 客户端、文档切分/检索
│   │   ├── tools/                 # Agent 工具，包括 OA 查询和知识库搜索
│   │   ├── llm.py                 # LLM 工厂函数
│   │   └── models.py              # 模型枚举定义
│   ├── api/                       # FastAPI 路由层
│   │   ├── chat_routers.py        # /chat/invoke 与 /chat/stream
│   │   ├── rag_routers.py         # 文本入库接口
│   │   ├── rag_upload_router.py   # 文件上传入库接口
│   │   ├── employee_routers.py    # 员工接口
│   │   ├── department_routers.py  # 部门接口
│   │   └── voice_routers.py       # 语音接口
│   ├── core/
│   │   └── config.py              # 项目配置与环境变量读取
│   ├── db/                        # 数据库连接、模型、Repository
│   ├── services/
│   │   └── conversation_service.py # 对话编排、调用路由分派 Agent
│   ├── utils/                     # 聊天消息转换等工具
│   ├── voice/                     # ASR/TTS 服务封装
│   ├── main.py                    # FastAPI 应用入口
│   └── run_sever.py               # 本地启动入口
├── chroma_data/                   # Chroma 本地持久化向量数据
├── eval/
│   └── rag_eval_dataset.jsonl     # RAG 检索测评集，50 条银行知识问题
├── mcp_server/                    # MCP 服务端示例
├── resource/
│   └── database.db                # 本地资源数据库文件
├── rag_chat_ui.py                 # Streamlit RAG 问答 UI
├── temp_银行知识库.docx           # 示例银行知识库文档
├── dedupe_chroma_v2.py            # Chroma 去重辅助脚本
├── test.py                        # 调试脚本
├── README.md                      # 项目说明
└── PROJECT_INSTRUCT.md            # 项目开发与协作说明
```

## 核心能力

### 1. RAG 文档入库

文件上传接口：

```text
POST /rag/upload-file
```

支持格式：

```text
.pdf, .txt, .md, .docx
```

入库流程：

```text
上传文件
-> 保存临时文件
-> LangChain Loader 解析为文本
-> 语义相关切分
-> bge-m3 embedding 向量化
-> 写入 Chroma handbook collection
-> 删除临时文件
```

核心代码：

- `app/api/rag_upload_router.py`
- `app/ai/rag/rag_service.py`
- `app/ai/rag/chromaClient.py`

### 2. 分层任务路由（规则初筛 + LLM 精判）

普通聊天链路不再在服务层预注入 RAG 上下文，而是由 Router 根据问题意图分派到不同层级的 Agent，检索交由各 Agent 自己的工具（如 `search_handbook`）完成。

路由策略：

```text
用户问题
-> rule_route()      # 零成本规则初筛（关键词/多步/开放式信号）
-> llm_route()       # 仅在规则模棱两可时调用 LLM 精判
-> RouteDecision     # tier + agent_id
-> Agent 回答
```

三层分派：

```text
简单任务        -> oa-agent / rag-agent / general-agent
复杂但流程明确 -> collaborative-agent（规划-执行-校验）
开放式探索     -> muti-agent-supervisor（动态调度）
```

任何 LLM 调用失败都会回退规则结果，规则无结论时回退 `ROUTER_FALLBACK_AGENT`，保证不阻断主链路。

核心代码：

- `app/ai/agent/router.py`
- `app/services/conversation_service.py`

### 3. 语义相关切分

当前 `split_documents()` 默认使用 embedding-based 语义切分，并保留原来的规则切分作为 fallback。

语义切分逻辑：

```text
原文
-> 按句子/段落切成基础语义单元
-> 用 bge-m3 计算相邻窗口 embedding
-> 计算语义距离
-> 在主题变化明显的位置断开
-> 保持原文顺序，不重排内容
```

如果 embedding 服务不可用，会回退到 `RecursiveCharacterTextSplitter`。

### 4. Agent 系统

默认 Agent：

```text
oa-assistant
```

已注册 Agent：

```text
oa-assistant          # 默认，ReAct，同时拥有 OA 与知识库工具
oa-agent              # 简单层：员工/部门/联系方式查询
rag-agent             # 简单层：制度/手册/知识库问答
general-agent         # 简单层：通用问答（无工具）
muti-agent-supervisor # 开放式探索：Supervisor 动态调度
collaborative-agent   # 复杂流程：规划-执行-校验
data-analysis-agent   # 数据分析
```

开启 `ENABLE_ROUTER` 后，`/chat/invoke` 与 `/chat/stream` 会忽略请求中的 `agent_id`，由 Router 自动选择目标 Agent。

Agent 注册入口：

```text
app/ai/agent/agents.py
```

主要 Agent 文件：

```text
app/ai/agent/router.py          # 分层路由
app/ai/agent/simple_agents.py   # oa-agent / rag-agent / general-agent
app/ai/agent/oa_assistant.py
app/ai/agent/multi_agent.py
app/ai/agent/collaborative_agent.py
```

### 5. 语音能力

语音接口包括：

```text
POST /voice/transcribe
POST /voice/speak
POST /voice/chat
```

ASR/TTS 当前通过 OpenAI 兼容接口调用：

- `app/voice/asr_service.py`
- `app/voice/tts_service.py`

需要配置：

```text
OPENAI_API_KEY
OPENAI_BASE_URL
VOICE_ASR_MODEL
VOICE_TTS_MODEL
```

## 配置项

配置文件：

```text
app/core/config.py
```

常用环境变量：

```text
HOST=127.0.0.1
PORT=8000
DEV=True
DATABASE_URL=mysql+asyncmy://root:root123@127.0.0.1:3306/ai_chatkit_db?charset=utf8mb4
DEFAULT_MODEL=qwen-turbo
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=bge-m3
CHROMA_PATH=./chroma_data
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
```

路由相关配置（`app/core/config.py`）：

```text
ENABLE_ROUTER=True           # 是否开启分层路由；关闭则回退按 agent_id 分发
ROUTER_USE_LLM=True          # 规则模棱两可时是否调 LLM 精判
ROUTER_LLM_MODEL=            # 路由精判专用模型，空则用 DEFAULT_MODEL
ROUTER_FALLBACK_AGENT=general-agent  # 路由无结论时的兑底 Agent
```

## 启动方式

### 1. 启动后端

```bash
python3 -m app.run_sever
```

默认地址：

```text
http://127.0.0.1:8000
```

接口文档：

```text
http://127.0.0.1:8000/docs
```

### 2. 启动 Streamlit RAG UI

```bash
streamlit run rag_chat_ui.py
```

UI 默认调用：

```text
http://127.0.0.1:8000
```

### 3. 启动 Ollama embedding 服务

RAG 入库和语义切分依赖本地 Ollama embedding 模型：

```bash
ollama serve
ollama pull bge-m3
```

## 常用接口

### 聊天

```text
POST /chat/invoke
POST /chat/stream
```

请求示例：

```json
{
  "message": "银行卡丢了怎么办？",
  "agent_id": "oa-assistant"
}
```

开启 `ENABLE_ROUTER` 时，`agent_id` 会被 Router 自动分派覆盖；如需手动指定 Agent，可将 `ENABLE_ROUTER` 设为 `False`。

### 文件入库

```text
POST /rag/upload-file
```

### 文本入库

```text
POST /rag/add-document
```

### 查看向量库分片数量

```text
GET /rag/count-docs
```

### 清空向量库

```text
DELETE /rag/clear-docs
```

## RAG 测评集

测评集位置：

```text
eval/rag_eval_dataset.jsonl
```

包含 50 条银行知识问答检索样例，每条包括：

```text
id
category
question
expected_source
expected_keywords
relevant_text
gold_answer
```

适合用于计算：

```text
Recall@1
Recall@3
Recall@5
MRR
```

## 已知注意事项

1. `resource/` 目录名可能与 Python 标准库 `resource` 冲突。某些情况下从项目根目录直接导入 Chroma 时，可能触发 `module 'resource' has no attribute 'getrlimit'`。如后续频繁遇到，建议将项目目录 `resource/` 改名为 `resources/` 并同步更新引用。
2. RAG 语义切分会增加模型调用，首次入库延迟会高于纯规则切分；开启 `ROUTER_USE_LLM` 后，只有规则模棱两可的问题才会额外调一次路由 LLM。
3. `rag_upload_router.py` 的 `/rag/clear-docs` 会清空向量库，请谨慎调用。
4. 当前 `/employee/get/{employee_id}` 与 `/employee/get/{employee_name}` 路由路径存在冲突风险，后续建议调整为更明确的路径。
