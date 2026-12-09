
"""
logging_config.py —— 统一日志配置
"""

import logging
import sys

from app.config import settings


def setup_logging() -> None:
    """在程序入口调用一次即可，不要在每个模块重复调用。"""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        stream=sys.stdout,
        format="%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,  # 重复调用时覆盖旧配置，避免 pytest 里配置叠加
    )
