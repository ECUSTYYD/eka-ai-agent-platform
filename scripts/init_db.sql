-- 启用 pgvector 扩展：让 Postgres 能存向量、算向量距离
CREATE EXTENSION IF NOT EXISTS vector;

-- pg_trgm：三元组模糊匹配，M3 关键词检索的备选方案
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ========== 表 1：文档原文 ==========
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT        NOT NULL DEFAULT 'default',
    source      TEXT        NOT NULL,
    title       TEXT,
    content     TEXT        NOT NULL,
    metadata    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents (tenant_id);

-- ========== 表 2：切块（父子结构，核心设计）==========
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT        NOT NULL DEFAULT 'default',
    document_id BIGINT      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id   BIGINT      REFERENCES chunks(id) ON DELETE CASCADE,
    level       SMALLINT    NOT NULL DEFAULT 1,
    content     TEXT        NOT NULL,
    token_count INT         NOT NULL DEFAULT 0,
    embedding   vector(512),
    metadata    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks (parent_id);

-- HNSW 向量索引：近似最近邻搜索，数据量大时全表扫描会慢到不可用
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ========== 表 3：查询日志（成本与效果分析的数据来源）==========
CREATE TABLE IF NOT EXISTS query_logs (
    id                BIGSERIAL PRIMARY KEY,
    tenant_id         TEXT      NOT NULL DEFAULT 'default',
    trace_id          TEXT,
    question          TEXT      NOT NULL,
    answer            TEXT,
    retrieved_ids     BIGINT[]  NOT NULL DEFAULT '{}',
    prompt_tokens     INT       NOT NULL DEFAULT 0,
    completion_tokens INT       NOT NULL DEFAULT 0,
    latency_ms        INT       NOT NULL DEFAULT 0,
    cache_hit         BOOLEAN   NOT NULL DEFAULT false,
    feedback          SMALLINT,
    engine            TEXT      DEFAULT 'llm',
    agent             TEXT,
    thread_id         TEXT,
    trace             JSONB     DEFAULT '[]'::jsonb,
    sources           JSONB     DEFAULT '[]'::jsonb,
    route_source      TEXT,
    fallback_reason   TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_tenant_created ON query_logs (tenant_id, created_at DESC);

-- ========== 表 4：审计日志（管理操作与鉴权失败）==========
CREATE TABLE IF NOT EXISTS audit_logs (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT        NOT NULL,
    actor       TEXT        NOT NULL,
    action      TEXT        NOT NULL,
    resource    TEXT,
    status      TEXT        NOT NULL,
    trace_id    TEXT,
    ip          TEXT,
    detail      JSONB       DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created ON audit_logs (tenant_id, created_at DESC);

-- ========== 表 5：应用元数据（如 Embedding 提供方）==========
CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
