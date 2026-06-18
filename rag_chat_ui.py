import streamlit as st
import requests
import json

# ===================== 全局配置（无需修改，适配你的后端） =====================
# 你的后端接口地址，和你启动的fastapi地址一致
BASE_URL = "http://127.0.0.1:8000"
# 问答接口（流式，打字机效果，推荐）
STREAM_CHAT_API = f"{BASE_URL}/chat/stream"
# 文档上传入库接口（适配你后端的rag_upload_router）
UPLOAD_FILE_API = f"{BASE_URL}/rag/upload-file"
# 可选：非流式问答接口（备用）
INVOKE_CHAT_API = f"{BASE_URL}/chat/invoke"
# 知识库统计 / 浏览接口（只读）
RAG_STATS_API = f"{BASE_URL}/rag/stats"
RAG_DOCUMENTS_API = f"{BASE_URL}/rag/documents"

# ===================== 页面基础设置 =====================
st.set_page_config(
    page_title="RAG问答助手",
    page_icon="💬",
    layout="wide",  # 宽布局，给左侧菜单留出空间
    initial_sidebar_state="expanded",  # 默认展开左侧菜单
)

# ===================== 初始化会话状态（历史对话、加载状态） =====================
if "messages" not in st.session_state:
    st.session_state.messages = []  # 存储对话历史
if "loading" not in st.session_state:
    st.session_state.loading = False  # 加载状态标识

# ===================== 左侧菜单：页面导航 =====================
with st.sidebar:
    st.title("📂 菜单")
    page = st.radio(
        "选择页面",
        options=["💬 对话", "📚 知识库"],
        label_visibility="collapsed",
    )


def render_tool_events(tool_events):
    """把工具调用传参/结果渲染成一个可折叠的小下拉框，而不是混进回复正文。"""
    if not tool_events:
        return
    names = [e["name"] for e in tool_events if e.get("kind") == "call" and e.get("name")]
    label = "🔧 工具调用" + (f"：{', '.join(names)}" if names else "")
    with st.expander(label, expanded=False):
        for e in tool_events:
            title = "📤 传参" if e.get("kind") == "call" else "📥 结果"
            name = e.get("name")
            st.markdown(f"**{title}**" + (f" · `{name}`" if name else ""))
            data = e.get("data")
            if isinstance(data, str):
                # 工具结果常为 JSON 字符串，尝试美化展示
                try:
                    st.json(json.loads(data))
                except (json.JSONDecodeError, TypeError):
                    st.code(data)
            else:
                st.json(data)


# ===================== 对话页面 =====================
def render_chat_page():
    st.title("💬 RAG 问答助手 (本地Qwen2:1.5b)")
    st.divider()

    # 渲染历史对话
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            tool_events = msg.get("tool_events")
            if tool_events:
                render_tool_events(tool_events)
            st.markdown(msg["content"])

    # 核心问答模块（流式请求，打字机效果）
    if prompt := st.chat_input("请输入你的问题..."):
        # 把用户问题加入对话历史并渲染
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 调用后端流式接口，生成AI回答
        with st.chat_message("assistant"):
            status_placeholder = st.empty()
            tool_placeholder = st.empty()
            message_placeholder = st.empty()
            full_response = ""
            tool_events = []

            # 构造请求参数，完美匹配你后端的 StreamInput 结构体
            # 如果 agent_id 为空字符串，不要发送该字段，让后端使用默认 DEFAULT_AGENT
            agent_id = ""  # 可改为显式的 'oa-assistant' 来指定代理
            if agent_id:
                request_data = {"agent_id": agent_id, "message": prompt}
            else:
                request_data = {"message": prompt}

            try:
                # 流式请求核心逻辑 # 开启流式响应
                response = requests.post(STREAM_CHAT_API, json=request_data, stream=True, timeout=60)
                response.raise_for_status()

                # 逐行解析流式返回的内容
                for line in response.iter_lines():
                    if line:
                        line = line.decode("utf-8").strip()
                        if line.startswith("data: "):
                            json_str = line[6:]
                            try:
                                data = json.loads(json_str)
                                msg_type = data.get("type")
                                # 真正的回复正文，拼接成打字机效果
                                if msg_type == "message" and "content" in data:
                                    full_response += data["content"]
                                    message_placeholder.markdown(full_response + "▌")
                                # 处理中的状态提示，临时显示，不进入回复正文
                                elif msg_type == "status":
                                    status_placeholder.caption(f"⏳ {data.get('content', '')}")
                                # 工具调用传参，放进下拉框
                                elif msg_type == "tool_call":
                                    for tc in data.get("tool_calls", []):
                                        tool_events.append({
                                            "kind": "call",
                                            "name": tc.get("name"),
                                            "data": tc.get("args"),
                                        })
                                    with tool_placeholder.container():
                                        render_tool_events(tool_events)
                                # 工具返回结果，放进下拉框
                                elif msg_type == "tool_result":
                                    tool_events.append({
                                        "kind": "result",
                                        "name": tool_events[-1]["name"] if tool_events else None,
                                        "data": data.get("content"),
                                    })
                                    with tool_placeholder.container():
                                        render_tool_events(tool_events)
                                elif msg_type == "error" and "content" in data:
                                    full_response = f"❌ 问答出错：{data['content']}"
                                    message_placeholder.markdown(full_response)
                            except json.JSONDecodeError:
                                continue
                # 最终渲染回答，去掉光标与状态提示
                status_placeholder.empty()
                message_placeholder.markdown(full_response)
            except Exception as e:
                full_response = f"❌ 问答出错：{str(e)}，请确认后端服务正常运行！"
                message_placeholder.markdown(full_response)

            # 把AI回答加入对话历史
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "tool_events": tool_events,
            })


# ===================== 知识库页面 =====================
def render_knowledge_page():
    st.title("📚 知识库管理")
    st.divider()

    # 1. 文档上传模块（适配你后端的入库接口）
    with st.expander("📁 上传知识库文档（支持PDF/TXT/MD/Word）", expanded=True):
        uploaded_file = st.file_uploader(
            "选择文件", type=["pdf", "txt", "md", "docx"], label_visibility="collapsed"
        )
        if st.button("✅ 上传并入库", disabled=uploaded_file is None):
            try:
                # 构造文件上传的请求体，完美匹配后端的rag_upload_router.py接口
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                res = requests.post(UPLOAD_FILE_API, files=files)
                res_data = res.json()
                if res.status_code == 200 and res_data["status"] == "success":
                    st.success(f"✅ {res_data['message']}")
                else:
                    st.error(f"❌ 上传失败: {res_data.get('detail', '未知错误')}")
            except Exception as e:
                st.error(f"❌ 连接后端失败，请确认后端服务已启动！错误：{str(e)}")

    # 2. 知识库浏览模块（只读可视化）
    with st.expander("📚 浏览知识库内容（只读）", expanded=True):
        if st.button("🔄 加载/刷新知识库"):
            st.session_state.rag_browser_loaded = True

        if st.session_state.get("rag_browser_loaded"):
            try:
                stats_res = requests.get(RAG_STATS_API, timeout=30)
                stats_data = stats_res.json().get("data", {})
                total = stats_data.get("total", 0)
                sources = stats_data.get("sources", [])

                c1, c2 = st.columns(2)
                c1.metric("总片段数 (chunks)", total)
                c2.metric("来源文件数", len(sources))

                # 来源分布
                source_options = ["全部来源"] + [s["source"] for s in sources]
                if sources:
                    st.caption("各来源片段数：")
                    st.dataframe(
                        [{"来源": s["source"], "片段数": s["count"]} for s in sources],
                        use_container_width=True,
                        hide_index=True,
                    )

                # 过滤 + 分页控件
                fc1, fc2, fc3 = st.columns([2, 1, 1])
                selected_source = fc1.selectbox("按来源过滤", source_options, key="rag_filter_source")
                page_size = fc2.number_input("每页", min_value=5, max_value=200, value=20, step=5, key="rag_page_size")
                page_no = fc3.number_input("页码", min_value=1, value=1, step=1, key="rag_page_no")

                params = {
                    "limit": int(page_size),
                    "offset": int((page_no - 1) * page_size),
                    "preview_chars": 300,
                }
                if selected_source and selected_source != "全部来源":
                    params["source"] = selected_source

                docs_res = requests.get(RAG_DOCUMENTS_API, params=params, timeout=30)
                docs_data = docs_res.json().get("data", {})
                items = docs_data.get("items", [])

                st.caption(
                    f"显示第 {params['offset'] + 1} - {params['offset'] + len(items)} 条，"
                    f"共 {docs_data.get('total', 0)} 条片段"
                )
                if not items:
                    st.info("没有可显示的片段。")
                for i, item in enumerate(items, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{params['offset'] + i}** · 来源：`{item.get('source')}` · "
                            f"长度：{item.get('content_length')} 字符"
                        )
                        st.text(item.get("preview", ""))
            except Exception as e:
                st.error(f"❌ 加载知识库失败，请确认后端服务正常运行！错误：{str(e)}")


# ===================== 根据菜单选择渲染对应页面 =====================
if page == "📚 知识库":
    render_knowledge_page()
else:
    render_chat_page()