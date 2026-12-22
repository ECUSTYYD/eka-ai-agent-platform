"""数据访问层：PostgreSQL/pgvector（生产）与 SQLite（零依赖演示）。

业务层只使用本文件的高层函数，不直接拼 SQL。SQLite 用 JSON 保存向量并在
Python 中计算余弦相似度，仅适合本地演示/测试；生产仍使用 pgvector HNSW。
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool

from app.config import settings

logger = logging.getLogger(__name__)

_pool: ThreadedConnectionPool | None = None
_backend = "uninitialized"
_sqlite_write_lock = threading.Lock()


# ============ 初始化与连接 ============

def _init_postgres() -> None:
    global _pool
    _pool = ThreadedConnectionPool(
        minconn=1,
        maxconn=10,
        dsn=settings.database_url,
        connect_timeout=settings.postgres_connect_timeout,
    )
    # 旧库平滑升级：新增演示追踪字段，不破坏原有表
    with get_cursor() as cur:
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS engine TEXT DEFAULT 'llm'")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS agent TEXT")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS thread_id TEXT")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS trace JSONB DEFAULT '[]'::jsonb")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS sources JSONB DEFAULT '[]'::jsonb")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS route_source TEXT")
        cur.execute("ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS fallback_reason TEXT")
        cur.execute(
            "CREATE TABLE IF NOT EXISTS app_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                resource TEXT,
                status TEXT NOT NULL,
                trace_id TEXT,
                ip TEXT,
                detail JSONB DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created "
            "ON audit_logs (tenant_id, created_at DESC)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_query_logs_tenant_created "
            "ON query_logs (tenant_id, created_at DESC)"
        )


@contextmanager
def _sqlite_conn():
    """SQLite 连接上下文：自动提交/回滚，并确保连接关闭，避免长跑进程泄漏句柄。"""
    import sqlite3

    path = settings.sqlite_path_abs
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_sqlite() -> None:
    with _sqlite_write_lock, _sqlite_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                source TEXT NOT NULL,
                title TEXT,
                content TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents(tenant_id);

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                parent_id INTEGER REFERENCES chunks(id) ON DELETE CASCADE,
                level INTEGER NOT NULL DEFAULT 1,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                embedding TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks(tenant_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                trace_id TEXT,
                question TEXT NOT NULL,
                answer TEXT,
                retrieved_ids TEXT NOT NULL DEFAULT '[]',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                feedback INTEGER,
                engine TEXT NOT NULL DEFAULT 'llm',
                agent TEXT,
                thread_id TEXT,
                trace TEXT NOT NULL DEFAULT '[]',
                sources TEXT NOT NULL DEFAULT '[]',
                route_source TEXT,
                fallback_reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_query_logs_tenant_created
                ON query_logs(tenant_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                resource TEXT,
                status TEXT NOT NULL,
                trace_id TEXT,
                ip TEXT,
                detail TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created
                ON audit_logs(tenant_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


def init_pool() -> None:
    """按配置初始化后端；auto 模式连接失败时明确降级到 SQLite。"""
    global _backend
    requested = (settings.app_db_backend or "auto").lower()
    if requested not in {"auto", "postgres", "sqlite"}:
        raise ValueError("APP_DB_BACKEND 只能是 auto/postgres/sqlite")

    if requested in {"auto", "postgres"}:
        try:
            _init_postgres()
            _backend = "postgres"
            logger.info("数据库后端: PostgreSQL + pgvector")
            return
        except Exception as exc:
            if requested == "postgres":
                raise
            logger.warning("PostgreSQL 不可用（%s），降级到 SQLite 演示库", exc)

    _init_sqlite()
    _backend = "sqlite"
    logger.info("数据库后端: SQLite（零依赖演示，向量在本地计算）")


def backend_name() -> str:
    return _backend


def ping() -> bool:
    """就绪探针：验证当前数据库后端可用。"""
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    if _backend == "sqlite":
        with _sqlite_conn() as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    return False


def close_pool() -> None:
    global _pool, _backend
    if _pool is not None:
        _pool.closeall()
        _pool = None
    _backend = "uninitialized"


@contextmanager
def get_conn():
    """PostgreSQL 连接上下文；保留给原有调用与事务使用。"""
    if _pool is None:
        raise RuntimeError("PostgreSQL 连接池未初始化")
    conn = _pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


@contextmanager
def get_cursor():
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cur
        finally:
            cur.close()


# ============ 通用序列化 ============

def _iso(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _row_dict(row: Any) -> dict[str, Any]:
    return dict(row)


def _loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============ 文档与分块 ============

def get_meta(key: str) -> str | None:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute("SELECT value FROM app_meta WHERE key=%s", (key,))
            row = cur.fetchone()
        return row["value"] if row else None
    with _sqlite_conn() as conn:
        row = conn.execute("SELECT value FROM app_meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(key: str, value: str) -> None:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "INSERT INTO app_meta(key,value) VALUES(%s,%s) "
                "ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",
                (key, value),
            )
        return
    with _sqlite_write_lock, _sqlite_conn() as conn:
        conn.execute(
            "INSERT INTO app_meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        conn.commit()


def reembed_children(vectors_by_id: dict[int, list[float]]) -> None:
    if not vectors_by_id:
        return
    if _backend == "postgres":
        with get_cursor() as cur:
            for chunk_id, vec in vectors_by_id.items():
                vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                cur.execute("UPDATE chunks SET embedding=%s::vector WHERE id=%s", (vec_str, chunk_id))
        return
    with _sqlite_write_lock, _sqlite_conn() as conn:
        for chunk_id, vec in vectors_by_id.items():
            conn.execute(
                "UPDATE chunks SET embedding=? WHERE id=?",
                (json.dumps(vec), chunk_id),
            )
        conn.commit()


def find_document_by_hash(tenant_id: str, source: str, content_hash: str) -> int | None:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "SELECT id FROM documents WHERE tenant_id=%s AND source=%s "
                "AND metadata->>'content_hash'=%s LIMIT 1",
                (tenant_id, source, content_hash),
            )
            row = cur.fetchone()
        return int(row["id"]) if row else None

    with _sqlite_conn() as conn:
        rows = conn.execute(
            "SELECT id, metadata FROM documents WHERE tenant_id=? AND source=?",
            (tenant_id, source),
        ).fetchall()
    for row in rows:
        if _loads(row["metadata"], {}).get("content_hash") == content_hash:
            return int(row["id"])
    return None


def create_document_with_chunks(
    *,
    tenant_id: str,
    source: str,
    title: str,
    text: str,
    content_hash: str,
    parents: list[dict[str, Any]],
    children: list[dict[str, Any]],
) -> int:
    """原子写入文档、parent 和 child；children 通过 parent_index 关联 parents。"""
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "INSERT INTO documents (tenant_id, source, title, content, metadata) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (tenant_id, source, title, text, json.dumps({"content_hash": content_hash})),
            )
            doc_id = cur.fetchone()["id"]
            parent_ids: dict[int, int] = {}
            for idx, parent in enumerate(parents):
                cur.execute(
                    "INSERT INTO chunks (tenant_id, document_id, level, content, token_count) "
                    "VALUES (%s, %s, 1, %s, %s) RETURNING id",
                    (tenant_id, doc_id, parent["content"], parent["token_count"]),
                )
                parent_ids[idx] = cur.fetchone()["id"]
            for child in children:
                vec = child.get("embedding") or []
                vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                parent_id = parent_ids.get(child.get("parent_index"))
                cur.execute(
                    "INSERT INTO chunks (tenant_id, document_id, parent_id, level, "
                    "content, token_count, embedding) VALUES (%s, %s, %s, 2, %s, %s, %s::vector)",
                    (tenant_id, doc_id, parent_id, child["content"], child["token_count"], vec_str),
                )
        return int(doc_id)

    with _sqlite_write_lock, _sqlite_conn() as conn:
        cur = conn.execute(
            "INSERT INTO documents (tenant_id, source, title, content, metadata, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (tenant_id, source, title, text, json.dumps({"content_hash": content_hash}), _now()),
        )
        doc_id = int(cur.lastrowid)
        parent_ids: dict[int, int] = {}
        for idx, parent in enumerate(parents):
            cur = conn.execute(
                "INSERT INTO chunks (tenant_id, document_id, level, content, token_count, created_at) "
                "VALUES (?, ?, 1, ?, ?, ?)",
                (tenant_id, doc_id, parent["content"], parent["token_count"], _now()),
            )
            parent_ids[idx] = int(cur.lastrowid)
        for child in children:
            parent_id = parent_ids.get(child.get("parent_index"))
            conn.execute(
                "INSERT INTO chunks (tenant_id, document_id, parent_id, level, content, "
                "token_count, embedding, created_at) VALUES (?, ?, ?, 2, ?, ?, ?, ?)",
                (
                    tenant_id, doc_id, parent_id, child["content"], child["token_count"],
                    json.dumps(child.get("embedding") or []), _now(),
                ),
            )
        conn.commit()
    return doc_id


def list_documents(tenant_id: str = "default") -> list[dict[str, Any]]:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "SELECT d.id, d.source, d.title, d.created_at, "
                "COUNT(c.id) FILTER (WHERE c.level=1) AS parent_count, "
                "COUNT(c.id) FILTER (WHERE c.level=2) AS child_count "
                "FROM documents d LEFT JOIN chunks c ON c.document_id=d.id "
                "WHERE d.tenant_id=%s GROUP BY d.id ORDER BY d.id DESC",
                (tenant_id,),
            )
            rows = cur.fetchall()
        items = []
        for row in rows:
            item = _row_dict(row)
            item["created_at"] = _iso(item["created_at"])
            item["chunks"] = int(item["parent_count"] or 0) + int(item["child_count"] or 0)
            items.append(item)
        return items

    with _sqlite_conn() as conn:
        rows = conn.execute(
            "SELECT d.id, d.source, d.title, d.created_at, "
            "SUM(CASE WHEN c.level=1 THEN 1 ELSE 0 END) AS parent_count, "
            "SUM(CASE WHEN c.level=2 THEN 1 ELSE 0 END) AS child_count "
            "FROM documents d LEFT JOIN chunks c ON c.document_id=d.id "
            "WHERE d.tenant_id=? GROUP BY d.id ORDER BY d.id DESC",
            (tenant_id,),
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["parent_count"] = int(item["parent_count"] or 0)
        item["child_count"] = int(item["child_count"] or 0)
        item["chunks"] = item["parent_count"] + item["child_count"]
        items.append(item)
    return items


def corpus_children(tenant_id: str = "default") -> list[dict[str, Any]]:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "SELECT id, document_id, content, embedding FROM chunks "
                "WHERE tenant_id=%s AND level=2",
                (tenant_id,),
            )
            rows = cur.fetchall()
        result = []
        for row in rows:
            item = _row_dict(row)
            vec = item.pop("embedding", None)
            item["embedding"] = list(vec) if vec is not None else []
            result.append(item)
        return result

    with _sqlite_conn() as conn:
        rows = conn.execute(
            "SELECT id, document_id, content, embedding FROM chunks "
            "WHERE tenant_id=? AND level=2",
            (tenant_id,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["id"] = int(item["id"])
        item["document_id"] = int(item["document_id"])
        item["embedding"] = _loads(item["embedding"], [])
        result.append(item)
    return result


def all_children_for_reembed() -> list[dict[str, Any]]:
    """跨租户读取所有 child 文本，仅用于 Embedding 提供方变化后的全量重建向量。"""
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute("SELECT id, content FROM chunks WHERE level=2 ORDER BY id")
            rows = cur.fetchall()
        return [{"id": int(r["id"]), "content": r["content"]} for r in rows]
    with _sqlite_conn() as conn:
        rows = conn.execute("SELECT id, content FROM chunks WHERE level=2 ORDER BY id").fetchall()
    return [{"id": int(r["id"]), "content": r["content"]} for r in rows]


def vector_search(query_vec: list[float], top_k: int, tenant_id: str = "default") -> list[dict[str, Any]]:
    if _backend == "postgres":
        vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
        with get_cursor() as cur:
            cur.execute(
                "SELECT id, content, document_id, 1 - (embedding <=> %s::vector) AS score "
                "FROM chunks WHERE tenant_id=%s AND level=2 "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec_str, tenant_id, vec_str, top_k),
            )
            rows = cur.fetchall()
        return [
            {"chunk_id": int(r["id"]), "document_id": int(r["document_id"]),
             "content": r["content"], "score": float(r["score"])}
            for r in rows
        ]

    # SQLite 演示：全量余弦扫描。向量已归一化，点积即余弦。
    scored = []
    for item in corpus_children(tenant_id):
        vec = item.get("embedding") or []
        if len(vec) != len(query_vec):
            continue
        score = sum(float(a) * float(b) for a, b in zip(query_vec, vec))
        scored.append({
            "chunk_id": item["id"], "document_id": item["document_id"],
            "content": item["content"], "score": score,
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def parents_for_children(child_ids: list[int], tenant_id: str = "default") -> list[dict[str, Any]]:
    """按 child_ids 顺序回溯 parent，并对同一 parent 去重。"""
    if not child_ids:
        return []
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                """
                SELECT c.id AS child_id, p.id AS parent_id, p.document_id, p.content
                FROM chunks c JOIN chunks p ON c.parent_id=p.id
                WHERE c.id=ANY(%s) AND c.tenant_id=%s AND p.tenant_id=%s
                """,
                (child_ids, tenant_id, tenant_id),
            )
            rows = cur.fetchall()
    else:
        placeholders = ",".join("?" for _ in child_ids)
        with _sqlite_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT c.id AS child_id, p.id AS parent_id, p.document_id, p.content
                FROM chunks c JOIN chunks p ON c.parent_id=p.id
                WHERE c.id IN ({placeholders}) AND c.tenant_id=? AND p.tenant_id=?
                """,
                (*child_ids, tenant_id, tenant_id),
            ).fetchall()

    by_child = {int(r["child_id"]): r for r in rows}
    ordered: list[dict[str, Any]] = []
    seen: set[int] = set()
    for child_id in child_ids:
        row = by_child.get(child_id)
        if not row:
            continue
        parent_id = int(row["parent_id"])
        if parent_id in seen:
            continue
        seen.add(parent_id)
        ordered.append({
            "chunk_id": parent_id,
            "document_id": int(row["document_id"]),
            "content": row["content"],
            "child_ids": [cid for cid, r in by_child.items() if int(r["parent_id"]) == parent_id],
        })
    return ordered


def counts(tenant_id: str = "default") -> dict[str, int]:
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM documents WHERE tenant_id=%s", (tenant_id,))
            documents = int(cur.fetchone()["n"])
            cur.execute("SELECT COUNT(*) AS n FROM chunks WHERE tenant_id=%s", (tenant_id,))
            chunks = int(cur.fetchone()["n"])
            cur.execute("SELECT COUNT(*) AS n FROM query_logs WHERE tenant_id=%s", (tenant_id,))
            queries = int(cur.fetchone()["n"])
        return {"documents": documents, "chunks": chunks, "queries": queries}

    with _sqlite_conn() as conn:
        documents = conn.execute("SELECT COUNT(*) n FROM documents WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
        chunks = conn.execute("SELECT COUNT(*) n FROM chunks WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
        queries = conn.execute("SELECT COUNT(*) n FROM query_logs WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
    return {"documents": int(documents), "chunks": int(chunks), "queries": int(queries)}


def reset_sqlite_demo(tenant_id: str = "default") -> None:
    if _backend != "sqlite":
        raise RuntimeError("只有 SQLite 演示库允许重置")
    with _sqlite_write_lock, _sqlite_conn() as conn:
        conn.execute("DELETE FROM query_logs WHERE tenant_id=?", (tenant_id,))
        conn.execute("DELETE FROM chunks WHERE tenant_id=?", (tenant_id,))
        conn.execute("DELETE FROM documents WHERE tenant_id=?", (tenant_id,))
        conn.commit()


# ============ 查询日志 ============

def insert_query_log(
    *,
    tenant_id: str = "default",
    trace_id: str,
    question: str,
    answer: str,
    retrieved_ids: list[int],
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    engine: str = "llm",
    agent: str | None = None,
    thread_id: str | None = None,
    trace: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    route_source: str | None = None,
    fallback_reason: str | None = None,
) -> None:
    trace = trace or []
    sources = sources or []
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "INSERT INTO query_logs (tenant_id, trace_id, question, answer, retrieved_ids, "
                "prompt_tokens, completion_tokens, latency_ms, engine, agent, thread_id, "
                "trace, sources, route_source, fallback_reason) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s)",
                (tenant_id, trace_id, question, answer, retrieved_ids, prompt_tokens,
                 completion_tokens, latency_ms, engine, agent, thread_id,
                 json.dumps(trace, ensure_ascii=False), json.dumps(sources, ensure_ascii=False),
                 route_source, fallback_reason),
            )
        return

    with _sqlite_write_lock, _sqlite_conn() as conn:
        conn.execute(
            "INSERT INTO query_logs (tenant_id, trace_id, question, answer, retrieved_ids, "
            "prompt_tokens, completion_tokens, latency_ms, engine, agent, thread_id, trace, "
            "sources, route_source, fallback_reason, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (tenant_id, trace_id, question, answer, json.dumps(retrieved_ids), prompt_tokens,
             completion_tokens, latency_ms, engine, agent, thread_id,
             json.dumps(trace, ensure_ascii=False), json.dumps(sources, ensure_ascii=False),
             route_source, fallback_reason, _now()),
        )
        conn.commit()


def insert_audit_log(
    *,
    tenant_id: str,
    actor: str,
    action: str,
    resource: str = "",
    status: str = "ok",
    trace_id: str = "-",
    ip: str = "",
    detail: dict[str, Any] | None = None,
) -> None:
    payload = json.dumps(detail or {}, ensure_ascii=False)
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                "INSERT INTO audit_logs (tenant_id, actor, action, resource, status, trace_id, ip, detail) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb)",
                (tenant_id, actor, action, resource, status, trace_id, ip, payload),
            )
        return
    with _sqlite_write_lock, _sqlite_conn() as conn:
        conn.execute(
            "INSERT INTO audit_logs (tenant_id, actor, action, resource, status, trace_id, ip, detail, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (tenant_id, actor, action, resource, status, trace_id, ip, payload, _now()),
        )
        conn.commit()


def list_audit_logs(limit: int = 20, tenant_id: str = "default") -> list[dict[str, Any]]:
    limit = max(1, min(limit, 100))
    columns = "id, tenant_id, actor, action, resource, status, trace_id, ip, detail, created_at"
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                f"SELECT {columns} FROM audit_logs WHERE tenant_id=%s ORDER BY id DESC LIMIT %s",
                (tenant_id, limit),
            )
            rows = cur.fetchall()
    else:
        with _sqlite_conn() as conn:
            rows = conn.execute(
                f"SELECT {columns} FROM audit_logs WHERE tenant_id=? ORDER BY id DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
    items = []
    for row in rows:
        item = _row_dict(row)
        item["id"] = int(item["id"])
        item["created_at"] = _iso(item.get("created_at"))
        item["detail"] = _loads(item.get("detail"), {})
        items.append(item)
    return items


def list_query_logs(limit: int = 20, tenant_id: str = "default") -> list[dict[str, Any]]:
    limit = max(1, min(limit, 100))
    columns = (
        "id, trace_id, question, answer, created_at, latency_ms, prompt_tokens, completion_tokens, "
        "engine, agent, thread_id, trace, sources, route_source, fallback_reason"
    )
    if _backend == "postgres":
        with get_cursor() as cur:
            cur.execute(
                f"SELECT {columns} FROM query_logs WHERE tenant_id=%s ORDER BY id DESC LIMIT %s",
                (tenant_id, limit),
            )
            rows = cur.fetchall()
    else:
        with _sqlite_conn() as conn:
            rows = conn.execute(
                f"SELECT {columns} FROM query_logs WHERE tenant_id=? ORDER BY id DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()

    items = []
    for row in rows:
        item = _row_dict(row)
        item["id"] = int(item["id"])
        item["created_at"] = _iso(item["created_at"])
        item["trace"] = _loads(item.get("trace"), [])
        item["sources"] = _loads(item.get("sources"), [])
        items.append(item)
    return items
