"""
scripts/cli_chat.py —— 命令行演示入口
不依赖 Web，直接在终端里问答。适合项目早期快速验证 RAG 链路。
输入 exit / quit 退出。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.logging_config import setup_logging  # noqa: E402
from app.rag.pipeline import answer_with_rag  # noqa: E402

setup_logging()


def main() -> None:
    print("企业智能知识助手（命令行版），输入 exit 退出")
    while True:
        question = input("\n问：").strip()
        if question.lower() in {"exit", "quit"}:
            print("再见")
            break
        if not question:
            continue
        try:
            answer = answer_with_rag(question)
            print("\n答：", answer.answer)
            if answer.sources:
                print("来源：", "、".join(answer.sources))
        except Exception as exc:
            # 命令行演示要给出明确错误，不要静默失败
            print(f"[错误] {exc}")


if __name__ == "__main__":
    main()
