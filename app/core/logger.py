"""结构化日志。

为什么不用 print？
- print 只能给人看；structlog 输出 JSON，能被 ELK/Loki 采集、检索、统计
- 每条日志自动携带 trace_id，一次请求经过的所有节点可以串成一条链路
"""

import logging
import sys
from contextvars import ContextVar

import structlog

from app.config import settings
from app.core.context import actor_var, tenant_id_var

# ContextVar：协程安全的"上下文变量"
# 一次请求开始时 set 一个 trace_id，这个请求里所有日志 get 到的都是同一个值
# default="-"：还没设置时用 "-" 占位，避免出现 null
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

def add_trace_id(_logger, _method, event_dict):
    """structlog 处理器：给每条日志注入 trace_id 与租户/操作者上下文。"""
    event_dict["trace_id"] = trace_id_var.get()
    event_dict["tenant_id"] = tenant_id_var.get()
    event_dict["actor"] = actor_var.get()
    return event_dict

def setup_logging(level: str | None = None) -> None:
    """初始化日志系统，应用启动时调用一次即可。"""
    level = (level or settings.log_level).upper()
    # 配置标准库 logging：放行到指定级别，不加额外格式（JSON 交给 structlog 渲染）
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level, logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,   # 合并 bind 的上下文字段
            structlog.processors.add_log_level,         # 加入 "level": "info"
            structlog.processors.TimeStamper(fmt="iso"),  # 加入 ISO8601 时间戳
            add_trace_id,                               # 加入我们的 trace_id
            structlog.processors.JSONRenderer(),        # 最后一步：渲染成 JSON
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level, logging.INFO),        ),
        logger_factory=structlog.PrintLoggerFactory(),
    )

# 全局 logger：全项目统一从这里导入
# 用法：from app.core.logger import logger
logger = structlog.get_logger()