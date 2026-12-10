"""
app/main.py —— FastAPI 应用入口
创建 app，注册路由，挂载静态页面。
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.logging_config import setup_logging

setup_logging()

app = FastAPI(
    title="企业智能知识助手",
    description="基于 DeepSeek + RAG + Function Calling 的内部知识问答服务",
    version="1.0.0",
)
"""
为什么要先 include_router 再 mount:
StaticFiles 挂在 "/" 会吞掉所有路径，把 /docs 和 /chat 也当成静态文件。
所以静态页面挂 /ui，是踩过坑后的稳妥写法。
"""
app.include_router(router)

WEB_DIR = Path(__file__).parent / "web"
if WEB_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="ui")
