"""全局配置中心（12-Factor：配置与代码分离）。

所有可调参数集中在 .env，代码里只通过 settings 读取。
生产环境（APP_ENV=prod/production）的强制约束由 app.core.security.validate_runtime_config 校验。
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2

    # Embedding
    embedding_model_path: str = "./models/bge-small-zh-v1.5"
    embedding_dim: int = 512

    # 数据库：auto=优先 PostgreSQL，失败降级 SQLite；postgres/sqlite 用于强制指定
    app_db_backend: str = "auto"
    sqlite_path: str = "./data/demo.db"
    database_url: str = "postgresql://eka:eka_dev_pwd@localhost:5433/eka"
    redis_url: str = "redis://localhost:6379/0"

    # 演示与启动
    allow_local_demo: bool = True
    auto_seed_demo: bool = True
    postgres_connect_timeout: int = 2

    # MCP：是否加载内置 MCP Server 的工具（server 不可用时自动降级为仅内置工具）
    mcp_enabled: bool = True

    # 安全与多租户
    # auth_mode: auto=配置了 API_KEYS 即强制鉴权，否则开放演示；api_key=强制鉴权；open=显式开放（仅非生产）
    auth_mode: str = "auto"
    # API_KEYS 格式：key:tenant:role[:name]，多条用逗号/分号/换行分隔；role 取 admin/user
    api_keys: str = ""
    # 每个身份/IP 每分钟请求上限，0 表示关闭（进程内滑动窗口；多副本需换 Redis）
    rate_limit_per_minute: int = 120
    # 逗号分隔的允许跨域来源；留空表示仅同源（不启用 CORS）
    cors_origins: str = ""
    # 请求体上限（字节），默认 8MB（文档上传业务限制为 5MB）
    max_request_bytes: int = 8 * 1024 * 1024
    # 是否暴露 Swagger/OpenAPI 文档（生产可按需关闭）
    enable_docs: bool = True

    # RAG
    chunk_size: int = 200
    chunk_overlap: int = 30
    retrieve_top_k: int = 20
    rerank_top_n: int = 10
    # 检索结果缓存 TTL（秒）；Redis 不可用时自动降级为无缓存
    retrieval_cache_ttl: int = 60
    # 精排器：lexical=零依赖词法精排；model=交叉编码器（需 fastembed + bge-reranker 模型）
    rerank_provider: str = "lexical"

    # 应用
    app_env: str = "dev"
    log_level: str = "INFO"
    max_agent_steps: int = 8

    @property
    def embedding_path_abs(self) -> Path:
        p = Path(self.embedding_model_path)
        return p if p.is_absolute() else ROOT_DIR / p

    @property
    def sqlite_path_abs(self) -> Path:
        p = Path(self.sqlite_path)
        return p if p.is_absolute() else ROOT_DIR / p

    @property
    def llm_configured(self) -> bool:
        key = (self.llm_api_key or "").strip()
        return bool(key) and not key.startswith("sk-your")

    @property
    def is_production(self) -> bool:
        return (self.app_env or "").strip().lower() in {"prod", "production"}

    @property
    def auth_required(self) -> bool:
        mode = (self.auth_mode or "auto").strip().lower()
        if mode == "api_key":
            return True
        if mode == "open":
            return False
        return bool((self.api_keys or "").strip())

    @property
    def cors_origin_list(self) -> list[str]:
        raw = (self.cors_origins or "").replace("\n", ",")
        return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


settings = Settings()
