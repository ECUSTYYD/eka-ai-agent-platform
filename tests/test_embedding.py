"""Embedding 编码器测试：需要本地 BGE 模型，不依赖数据库/网络。

模型首次加载约 1~2 秒，后续测试复用同一进程内的单例。
"""

import numpy as np

from app.config import settings
from app.rag.embedding import (
    build_embedder,
    cosine_similarity,
    embed_documents,
    embed_query,
)


class TestEmbeddingShape:
    def test_维度与配置一致(self):
        vecs = embed_documents(["测试一句话"])
        assert len(vecs) == 1
        assert len(vecs[0]) == settings.embedding_dim  # 512

    def test_批量编码数量对齐(self):
        vecs = embed_documents(["第一句", "第二句", "第三句"])
        assert len(vecs) == 3

    def test_返回原生list而非numpy数组(self):
        vecs = embed_documents(["类型检查"])
        assert isinstance(vecs, list)
        assert isinstance(vecs[0], list)
        assert isinstance(vecs[0][0], float)


class TestNormalization:
    def test_文档向量已归一化(self):
        vec = embed_documents(["归一化测试"])[0]
        norm = float(np.linalg.norm(np.array(vec)))
        assert abs(norm - 1.0) < 1e-5

    def test_query向量已归一化(self):
        vec = embed_query("归一化测试")
        norm = float(np.linalg.norm(np.array(vec)))
        assert abs(norm - 1.0) < 1e-5


class TestSemanticRetrieval:
    def test_语义相关的相似度更高(self):
        docs = [
            "年假天数根据工龄计算，入职满三年享有十天年假",
            "公司实行弹性工作制，周末双休",
            "报销需在三十天内提交发票",
        ]
        doc_vecs = embed_documents(docs)
        q_vec = embed_query("入职满三年有几天年假")
        scores = [cosine_similarity(q_vec, dv) for dv in doc_vecs]
        # 第一条（年假）应排第一
        assert scores.index(max(scores)) == 0

    def test_embedder单例复用(self):
        assert build_embedder() is build_embedder()


class TestCosine:
    def test_相同向量相似度为1(self):
        v = embed_query("完全相同的一句话")
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-5

    def test_取值范围在负一到一(self):
        a = embed_query("苹果")
        b = embed_query("量子力学")
        s = cosine_similarity(a, b)
        assert -1.0 <= s <= 1.0
