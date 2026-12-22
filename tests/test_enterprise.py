"""企业级能力回归：API Key 鉴权、RBAC、租户隔离、审计、限流、探针、指标、错误脱敏与配置校验。"""

from __future__ import annotations

import json

import pytest

from app.config import Settings, settings
from app.core.security import rate_limiter, validate_runtime_config
from app.db import database

API_KEYS = (
    "eka_admin_key_123:acme:admin:alice,"
    "eka_user_key_456:acme:user:bob,"
    "eka_other_admin_789:globex:admin:carol"
)
USER_HEADERS = {"X-API-Key": "eka_user_key_456"}
ADMIN_HEADERS = {"X-API-Key": "eka_admin_key_123"}
OTHER_ADMIN_HEADERS = {"X-API-Key": "eka_other_admin_789"}


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def _enable_auth(monkeypatch, limit: int = 1000) -> None:
    monkeypatch.setattr(settings, "auth_mode", "auto")
    monkeypatch.setattr(settings, "api_keys", API_KEYS)
    monkeypatch.setattr(settings, "rate_limit_per_minute", limit)


def test_auth_rejects_missing_and_invalid_key(client, monkeypatch):
    _enable_auth(monkeypatch)

    missing = client.get("/api/documents")
    assert missing.status_code == 401
    assert "API Key" in missing.json()["detail"]
    assert missing.headers["x-trace-id"] == missing.json()["trace_id"]

    invalid = client.post(
        "/api/chat",
        json={"question": "入职满一年有几天年假？"},
        headers={"X-API-Key": "wrong-key-000000"},
    )
    assert invalid.status_code == 401

    # 公开健康检查不泄露租户计数
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["authenticated"] is False
    assert data["auth_required"] is True
    assert "documents" not in data

    me_missing = client.get("/api/auth/me").json()
    assert me_missing["authenticated"] is False
    assert me_missing["reason"] == "missing"

    me_user = client.get("/api/auth/me", headers=USER_HEADERS).json()
    assert me_user["authenticated"] is True
    assert me_user["tenant_id"] == "acme"
    assert me_user["role"] == "user"

    system_audits = database.list_audit_logs(50, "_system")
    failures = [item for item in system_audits if item["action"] == "auth.failed"]
    assert len(failures) >= 2
    assert any(item["detail"].get("reason") == "invalid" for item in failures)


def test_rbac_user_cannot_admin_but_can_chat(client, monkeypatch):
    _enable_auth(monkeypatch)

    chat = client.post(
        "/api/chat",
        json={"question": "入职满一年有几天年假？"},
        headers=USER_HEADERS,
    )
    assert chat.status_code == 200
    assert chat.json()["answer"]

    docs = client.get("/api/documents", headers=USER_HEADERS)
    assert docs.status_code == 200

    upload = client.post(
        "/api/documents/ingest",
        files={"file": ("rbac.txt", b"hello rbac", "text/plain")},
        headers=USER_HEADERS,
    )
    assert upload.status_code == 403
    assert client.post("/api/demo/reset", headers=USER_HEADERS).status_code == 403
    assert client.get("/api/monitor/overview", headers=USER_HEADERS).status_code == 403
    assert client.get("/api/monitor/logs", headers=USER_HEADERS).status_code == 403
    assert client.get("/api/monitor/audit", headers=USER_HEADERS).status_code == 403
    assert client.post("/api/eval/retrieval", json={"limit": 1}, headers=USER_HEADERS).status_code == 403

    assert client.get("/api/monitor/overview", headers=ADMIN_HEADERS).status_code == 200
    assert client.post("/api/eval/retrieval", json={"limit": 1}, headers=ADMIN_HEADERS).status_code == 200


def test_tenant_isolation_documents_retrieval_logs_audit(client, monkeypatch):
    _enable_auth(monkeypatch)

    content = "星环差旅补贴条款：员工前往星环基地出差，每日补贴 678 元，需提供星环通行发票。"
    upload = client.post(
        "/api/documents/ingest",
        files={"file": ("星环条款.txt", content.encode("utf-8"), "text/plain")},
        headers=ADMIN_HEADERS,
    )
    assert upload.status_code == 200, upload.text

    acme_docs = client.get("/api/documents", headers=ADMIN_HEADERS).json()
    assert any(item["source"] == "星环条款.txt" for item in acme_docs["items"])

    other_docs = client.get("/api/documents", headers=OTHER_ADMIN_HEADERS).json()
    assert all(item["source"] != "星环条款.txt" for item in other_docs["items"])

    acme_debug = client.post(
        "/api/retrieval/debug", json={"query": "星环基地补贴"}, headers=ADMIN_HEADERS
    ).json()
    assert any("星环" in hit["content"] for hit in acme_debug["reranked"])

    other_debug = client.post(
        "/api/retrieval/debug", json={"query": "星环基地补贴"}, headers=OTHER_ADMIN_HEADERS
    ).json()
    assert other_debug["reranked"] == [] and other_debug["parents"] == []

    answer_response = client.post(
        "/api/chat",
        json={"question": "星环基地出差每日补贴多少元？"},
        headers=ADMIN_HEADERS,
    )
    answer = answer_response.json()
    acme_trace_id = answer_response.headers["x-trace-id"]
    assert "678" in answer["answer"]
    assert answer["sources"]

    refused = client.post(
        "/api/chat",
        json={"question": "星环基地出差每日补贴多少元？"},
        headers=OTHER_ADMIN_HEADERS,
    ).json()
    assert "无法回答" in refused["answer"]
    assert refused["sources"] == []

    acme_logs = client.get("/api/monitor/logs?limit=10", headers=ADMIN_HEADERS).json()["items"]
    assert any(item["trace_id"] == acme_trace_id for item in acme_logs)
    other_logs = client.get("/api/monitor/logs?limit=10", headers=OTHER_ADMIN_HEADERS).json()["items"]
    assert all(item["trace_id"] != acme_trace_id for item in other_logs)

    acme_audit = client.get("/api/monitor/audit?limit=20", headers=ADMIN_HEADERS).json()["items"]
    assert any(
        item["action"] == "document.ingest" and item["resource"] == "星环条款.txt" and item["actor"] == "alice"
        for item in acme_audit
    )
    other_audit = client.get("/api/monitor/audit?limit=20", headers=OTHER_ADMIN_HEADERS).json()["items"]
    assert all(item["resource"] != "星环条款.txt" for item in other_audit)


def test_rate_limit_per_identity(client, monkeypatch):
    _enable_auth(monkeypatch, limit=2)

    assert client.get("/api/stats", headers=USER_HEADERS).status_code == 200
    assert client.get("/api/stats", headers=USER_HEADERS).status_code == 200
    limited = client.get("/api/stats", headers=USER_HEADERS)
    assert limited.status_code == 429
    assert limited.json()["detail"]
    assert int(limited.headers["retry-after"]) >= 1
    # 不同身份使用独立限流桶
    assert client.get("/api/stats", headers=ADMIN_HEADERS).status_code == 200


def test_health_probes_and_metrics(client):
    live = client.get("/api/health/live")
    assert live.status_code == 200 and live.json()["status"] == "alive"

    ready = client.get("/api/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["backend"] == "sqlite"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "text/plain" in metrics.headers["content-type"]
    body = metrics.text
    assert "eka_http_requests_total" in body
    assert "eka_http_request_duration_seconds_bucket" in body
    assert "eka_build_info" in body
    assert 'backend="sqlite"' in body


def test_error_sanitization_hides_internal_details(client, monkeypatch):
    def boom(tenant_id="default"):
        raise RuntimeError("SECRET_INTERNAL_DETAIL_XYZ")

    monkeypatch.setattr(database, "list_documents", boom)
    response = client.get("/api/documents")
    assert response.status_code == 500
    data = response.json()
    assert data["detail"] == "服务内部错误，请稍后重试"
    assert "SECRET_INTERNAL_DETAIL_XYZ" not in response.text
    assert data["trace_id"] and response.headers["x-trace-id"] == data["trace_id"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_open_mode_tenant_header_isolation_and_validation(client):
    content = "木星专项规则：木星实验室内网申请需提前三天提交。"
    upload = client.post(
        "/api/documents/ingest",
        files={"file": ("木星规则.txt", content.encode("utf-8"), "text/plain")},
        headers={"X-Tenant-Id": "alpha"},
    )
    assert upload.status_code == 200, upload.text

    alpha = client.get("/api/documents", headers={"X-Tenant-Id": "alpha"}).json()
    beta = client.get("/api/documents", headers={"X-Tenant-Id": "beta"}).json()
    default = client.get("/api/documents").json()
    assert any(item["source"] == "木星规则.txt" for item in alpha["items"])
    assert all(item["source"] != "木星规则.txt" for item in beta["items"])
    assert all(item["source"] != "木星规则.txt" for item in default["items"])

    bad = client.get("/api/documents", headers={"X-Tenant-Id": "../etc"})
    assert bad.status_code == 400


def test_request_body_limit_returns_413(client, monkeypatch):
    monkeypatch.setattr(settings, "max_request_bytes", 2048)
    oversized = {"question": "a" * 4096}
    response = client.post("/api/chat", json=oversized)
    assert response.status_code == 413
    assert response.json()["detail"] == "请求体过大"


def test_production_config_validation():
    valid = dict(
        app_env="production",
        app_db_backend="postgres",
        auto_seed_demo=False,
        llm_api_key="sk-real-production-key",
        api_keys="eka_admin_key_123:acme:admin:alice",
        auth_mode="auto",
        cors_origins="https://console.example.com",
    )
    validate_runtime_config(Settings(_env_file=None, **valid))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "api_keys": "", "auth_mode": "open"}))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "api_keys": ""}))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "app_db_backend": "sqlite"}))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "auto_seed_demo": True}))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "llm_api_key": "sk-your-key-here"}))

    with pytest.raises(RuntimeError):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "cors_origins": "*"}))

    with pytest.raises((ValueError, RuntimeError)):
        validate_runtime_config(Settings(_env_file=None, **{**valid, "api_keys": "short:x:admin"}))

    # 开发环境默认开放演示仍然合法
    validate_runtime_config(Settings(_env_file=None, app_env="dev", api_keys="", auth_mode="auto"))


def test_open_mode_auth_me_and_cors_config():
    cfg = Settings(_env_file=None, cors_origins="http://localhost:5173, https://console.example.com/")
    assert cfg.cors_origin_list == ["http://localhost:5173", "https://console.example.com"]
    assert Settings(_env_file=None, cors_origins="").cors_origin_list == []
    assert Settings(_env_file=None, api_keys="").auth_required is False
    assert Settings(_env_file=None, api_keys="eka_admin_key_123:acme:admin").auth_required is True


def test_document_response_is_json_serializable(client):
    # 确保审计/日志数据结构可直接 JSON 序列化（无 datetime/自定义对象泄漏）
    response = client.get("/api/monitor/audit")
    assert response.status_code == 200
    json.dumps(response.json(), ensure_ascii=False)
