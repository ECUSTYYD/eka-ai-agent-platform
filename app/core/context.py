"""请求上下文 ContextVar：租户、角色、操作者与客户端 IP。

中间件在请求入口 set，finally 里 reset；异步子任务会复制当前上下文，
因此 asyncio.to_thread / LangGraph 节点都能读到同一个租户身份。
"""

from contextvars import ContextVar

tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="default")
role_var: ContextVar[str] = ContextVar("role", default="anonymous")
actor_var: ContextVar[str] = ContextVar("actor", default="anonymous")
client_ip_var: ContextVar[str] = ContextVar("client_ip", default="")


def current_tenant_id() -> str:
    return tenant_id_var.get() or "default"


def current_role() -> str:
    return role_var.get()


def current_actor() -> str:
    return actor_var.get()


def current_client_ip() -> str:
    return client_ip_var.get()
