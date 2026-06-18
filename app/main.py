from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
# 跨域资源共享（CORS）的全局中间件，FastAPI 基于 Starlette 开发，所以直接复用 Starlette 的官方跨域中间件；

from app.api.department_routers import department_router
from app.api.chat_routers import chat_router
from app.api.data_analysis_router import data_analysis_router
from app.api.employee_routers import employee_router
from app.api.rag_routers import rag_router
from app.api.rag_upload_router import rag_upload_router
from app.api.voice_routers import voice_router
from app.db import models  # noqa: F401 - import models so SQLModel metadata is populated
from app.db.database import create_db_and_tables
# chat_router(AI 聊天接口)、employee_router(员工信息查询接口)、department_router(部门信息查询接口)，


@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_db_and_tables()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,             # 指定要注册的中间件类型为「跨域中间件」
    allow_origins=["*"],        # 允许哪些「前端源地址」访问后端接口
    allow_credentials=True,     # 是否允许前端请求携带「Cookie/Token」等凭证信息,(项目如果有用户登录认证，前端需要携带 Token，必须开启这个配置)
    allow_methods=["*"],        # 允许哪些「HTTP 请求方法」访问接口
    allow_headers=["*"],        # 允许前端请求携带哪些「请求头」,Content-Type/Authorization 等
)  # 注册跨域中间件

app.include_router(chat_router)
app.include_router(data_analysis_router)
app.include_router(employee_router)
app.include_router(department_router)
app.include_router(rag_router)
app.include_router(rag_upload_router)
app.include_router(voice_router)
