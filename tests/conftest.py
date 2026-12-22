"""pytest 全局夹具：强制使用临时 SQLite + hash 向量，测试不依赖 Docker/网络。"""

import os
import tempfile
from pathlib import Path

import pytest

_TEST_DIR = Path(tempfile.mkdtemp(prefix="eka-tests-"))
os.environ["APP_DB_BACKEND"] = "sqlite"
os.environ["SQLITE_PATH"] = str(_TEST_DIR / "test.db")
os.environ["EMBEDDING_MODEL_PATH"] = str(_TEST_DIR / "missing-bge")
os.environ["LLM_API_KEY"] = ""
os.environ["AUTO_SEED_DEMO"] = "true"


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as c:
        yield c

