"""
run backend server.
"""

import asyncio
import sys
import uvicorn
from dotenv import load_dotenv
from app.core.config import settings

load_dotenv()

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.is_dev())
    # main:app → 表示加载当前目录下的main.py文件中，定义的名为app的 FastAPI 实例
    # host=settings.HOST 服务绑定的 IP 地址,从settings中读取，对应.env文件中的HOST配置；
    # port=settings.PORT 服务运行的端口号,从settings中读取，对应.env文件中的PORT配置，你的项目默认是8000
    # reload=settings.is_dev() 开发环境「热重载」开关 True：当你修改项目中的任何代码，服务会自动重启，无需手动停止再启动；False：代码修改后不会自动重启，生产环境必须关闭