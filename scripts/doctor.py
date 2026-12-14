"""
scripts/doctor.py —— 启动自检
一键检查：依赖是否装齐、Key 是否配置、向量库是否有数据、API 能否连通。
遇到"服务起不来"先跑这个，不用瞎猜。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.logging_config import setup_logging  # noqa: E402

setup_logging()


def check(name: str, ok: bool, detail: str) -> bool:
    mark = "OK  " if ok else "FAIL"
    print(f"[{mark}] {name}: {detail}")
    return ok


def main() -> None:
    results: list[bool] = []

    # 1. 配置文件
    env_exists = Path(".env").exists()
    results.append(check(".env 文件", env_exists, "存在" if env_exists else "不存在，请复制 .env.example"))

    # 2. 关键配置
    problems = settings.validate()
    results.append(check("配置项", not problems, "；".join(problems) if problems else "全部合法"))

    # 3. 依赖
    for module, package in [
        ("chromadb", "chromadb"),
        ("fastapi", "fastapi"),
        ("sklearn", "scikit-learn"),
        ("requests", "requests"),
    ]:
        try:
            __import__(module)
            results.append(check(f"依赖 {package}", True, "已安装"))
        except ImportError:
            results.append(check(f"依赖 {package}", False, "未安装，请 pip install -r requirements.txt"))

    # 4. 向量库
    try:
        from app.rag.retriever import get_store

        count = get_store().count()
        results.append(check("向量库", count > 0, f"{count} 条数据（为 0 请先运行 ingest.py）"))
    except Exception as exc:
        results.append(check("向量库", False, str(exc)))

    # 5. 模型连通性（可选，避免没网时 doctor 卡住）
    if "--online" in sys.argv and settings.deepseek_api_key:
        try:
            from app.llm.client import chat_text

            answer = chat_text("只回复 OK", max_tokens=10)
            results.append(check("DeepSeek 连通", bool(answer), answer[:40]))
        except Exception as exc:
            results.append(check("DeepSeek 连通", False, str(exc)))

    print("\n" + ("所有检查通过" if all(results) else "存在未通过项，请按上面提示处理"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
