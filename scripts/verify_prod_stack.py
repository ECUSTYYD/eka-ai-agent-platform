"""本地 Docker 生产栈冒烟：验证 PostgreSQL/pgvector + Redis 真实链路。

前置：
    docker compose up -d postgres redis
    python scripts/verify_prod_stack.py

说明：默认强制 hash 向量 + local_demo（不消耗 LLM Token / 不加载大模型），
会向默认租户写入演示手册与少量验证日志，仅用于本地/预发环境验证，不要对生产库执行。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# 在导入 app 之前固定验证环境
os.environ["APP_DB_BACKEND"] = "postgres"
os.environ["AUTO_SEED_DEMO"] = "false"
os.environ["EMBEDDING_MODEL_PATH"] = "./models/__verify_missing__"
os.environ["LLM_API_KEY"] = ""


def main() -> int:
    from app.agent.service import run_local_agent
    from app.core import cache
    from app.db import database
    from app.rag import service as rag_service
    from app.rag.retriever import debug_search

    try:
        database.init_pool()
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 无法连接 PostgreSQL（请先 docker compose up -d postgres redis）: {exc}")
        return 1

    try:
        assert database.backend_name() == "postgres", database.backend_name()
        assert database.ping(), "PostgreSQL ping 失败"
        print("[OK] backend=postgres, ping=True")

        counts = database.counts()
        if counts["documents"] == 0:
            seeded = rag_service.seed_demo_handbook()
            print(f"[OK] 已写入演示手册 doc_id={seeded.get('doc_id')} chunks={seeded.get('chunks')}")

        debug = debug_search("入职满三年有几天年假", tenant_id="default")
        assert debug["parents"], "pgvector 检索无结果"
        print(f"[OK] pgvector 检索 parents={len(debug['parents'])}, reranked={len(debug['reranked'])}")

        assert cache.cache_status() == "redis", cache.cache_status()
        key = cache.retrieval_cache_key("入职满三年有几天年假", 20, "default")
        assert cache.cache_get(key) is not None, "Redis 未写入检索缓存"
        debug_search("入职满三年有几天年假", tenant_id="default")
        print("[OK] Redis 检索缓存已写入并命中")

        result = asyncio.run(run_local_agent("入职满三年有几天年假？", "verify-prod-stack", ""))
        assert result["sources"], "问答链路无来源"
        print(f"[OK] 问答链路 engine={result['engine']}, sources={len(result['sources'])}")

        database.insert_audit_log(
            tenant_id="default", actor="verify", action="verify.prod_stack",
            resource="local-docker", status="ok",
        )
        assert database.list_query_logs(5, "default"), "查询日志为空"
        assert database.list_audit_logs(5, "default"), "审计日志为空"
        print("[OK] query_logs / audit_logs 可读写")
        print("VERIFY_PROD_STACK_PASS")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    finally:
        database.close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
