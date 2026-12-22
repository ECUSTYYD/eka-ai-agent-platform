"""API 集成测试：打真实 HTTP 接口（测试使用临时 SQLite + hash 向量，无需 Docker）。

不测试需要真实 LLM 计费的 happy path，聚焦：
  - 服务存活、统计接口
  - Pydantic 入参校验（422）——这些在进业务逻辑前就被拦截，不花 LLM 钱
LLM 链路的正确性由 eval/ 评估脚本和手工验证覆盖。
"""


class TestHealthAndStats:
    def test_health_返回ok(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_根路径返回项目信息(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "docs" in r.json()

    def test_stats_返回三个计数(self, client):
        r = client.get("/api/stats")
        assert r.status_code == 200
        data = r.json()
        assert {"documents", "chunks", "queries"} <= set(data.keys())
        assert all(isinstance(v, int) for v in data.values())


class TestChatValidation:
    def test_空问题被422拦截(self, client):
        r = client.post("/api/chat", json={"question": ""})
        assert r.status_code == 422
        locs = [item["loc"] for item in r.json()["detail"]]
        assert ["body", "question"] in locs

    def test_缺question字段被422拦截(self, client):
        r = client.post("/api/chat", json={"thread_id": "x"})
        assert r.status_code == 422

    def test_非法mode被422拦截(self, client):
        r = client.post("/api/chat", json={"question": "测试", "mode": "expert"})
        assert r.status_code == 422
        assert r.json()["detail"][0]["loc"] == ["body", "mode"]

    def test_合法mode默认值不报错(self, client):
        # 只校验 schema 层接受 single/multi，不真正发起 LLM（用一个会快速失败的方式）
        # 这里仅验证枚举本身合法：通过 OpenAPI schema 检查
        schema = client.get("/openapi.json").json()
        mode_prop = schema["components"]["schemas"]["ChatRequest"]["properties"]["mode"]
        assert "single" in str(mode_prop) and "multi" in str(mode_prop)
