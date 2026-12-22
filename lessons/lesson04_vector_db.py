"""第 4 课：向量数据库——把向量存下来，随时检索。

第 3 课的向量只在内存里，程序一关全没了。真实系统里：
  文档只需入库一次，之后每次提问都能秒级检索。

这节课做三件事：
  ① 用 SQLite 建一张 chunks 表，把 7 个 chunk 和它们的向量存进文件
  ② 模拟"第二次运行"：不重新编码文档，直接从库里读向量做检索
  ③ 理解暴力扫描 vs 向量索引的本质区别

为什么用 SQLite 而不是 pgvector？
  SQLite 是 Python 内置的，零安装零依赖，先把"存取向量"这件事跑通。
  生产环境换 pgvector 只需要改连接和检索 SQL（docker-compose.yml 已备好），
  概念完全一样：建表 → 存向量 → 距离排序 → top_k。
"""

import re
import sqlite3

import numpy as np
from sentence_transformers import SentenceTransformer

DB_PATH = "lessons/data/vectors.db"

# ========== ① 建表 ==========
# 表结构是最小化的向量库设计：
#   id        主键
#   content   原文（检索命中后要拿给 LLM 看）
#   embedding 向量本体，以 float32 二进制（BLOB）存储
#
# 面试点：向量为什么不用 JSON 文本存？
#   512 维 float 存成文本约 5KB，存成 float32 二进制只有 2KB，
#   且二进制可以直接被 numpy 零拷贝解析，速度快几十倍。
conn = sqlite3.connect(DB_PATH)
conn.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT NOT NULL,
        embedding BLOB NOT NULL
    )
""")
conn.execute("DELETE FROM chunks")  # 清空重灌，保证重复运行结果一致

# ========== ② 分块 + 编码（和第 2、3 课相同）==========
text = open("lessons/data/handbook.txt", encoding="utf-8").read()
sentences = re.split(r"(?<=[。！？.!?])\s*", text)
sentences = [s.strip() for s in sentences if s.strip()]


def count_tokens(t: str) -> int:
    chinese = len(re.findall(r"[一-鿿]", t))
    return chinese + (len(t) - chinese) // 4


def split_chunks(sents, chunk_size=100, overlap=20):
    chunks, current, cur = [], [], 0
    for s in sents:
        t = count_tokens(s)
        if cur + t > chunk_size and current:
            chunks.append("".join(current))
            kept, kt = [], 0
            for x in reversed(current):
                kept.insert(0, x)
                kt += count_tokens(x)
                if kt >= overlap:
                    break
            current, cur = kept, kt
        current.append(s)
        cur += t
    if current:
        chunks.append("".join(current))
    return chunks


print("加载模型...")
model = SentenceTransformer("models/bge-small-zh-v1.5")
chunks = split_chunks(sentences)
vecs = model.encode(chunks, normalize_embeddings=True)

# ========== ③ 入库 ==========
# vec.astype("float32").tobytes()：numpy 数组 → 原始字节流
for content, vec in zip(chunks, vecs):
    conn.execute(
        "INSERT INTO chunks (content, embedding) VALUES (?, ?)",
        (content, vec.astype("float32").tobytes()),
    )
conn.commit()
print(f"已入库 {len(chunks)} 个 chunk → {DB_PATH}\n")

# ========== ④ 检索：模拟一次全新的查询 ==========
# 关键点：下面这段不依赖上面的 chunks/vecs 变量，
# 数据全部从数据库读——这就是"持久化"的意义。
def search(query: str, top_k: int = 3) -> list[tuple[float, str]]:
    """从 SQLite 读全部向量，计算余弦相似度，返回 top_k。"""
    q_vec = model.encode(query, normalize_embeddings=True).astype("float32")

    rows = conn.execute("SELECT content, embedding FROM chunks").fetchall()

    # BLOB → numpy：np.frombuffer 零拷贝解析， .reshape 不需要，一维即可
    db_vecs = np.array([np.frombuffer(row[1], dtype="float32") for row in rows])

    # 矩阵乘法一次算完全部点积（向量已归一化 = 余弦相似度）
    # db_vecs: (7, 512)  q_vec: (512,)  →  scores: (7,)
    scores = db_vecs @ q_vec

    # argsort 升序，[::-1] 反转成降序，取前 top_k 个下标
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), rows[i][0]) for i in top_idx]


query = "入职满三年有几天年假"
print(f"query: {query}\n")
for rank, (score, content) in enumerate(search(query), 1):
    print(f"  TOP{rank}  相似度 {score:.4f}  {content[:38]}...")

# ========== ⑤ 暴力扫描 vs 向量索引（面试核心）==========
# 我们刚才的做法叫"暴力扫描"（brute force / flat search）：
#   每次查询都把全部 N 个向量读出来算一遍距离，复杂度 O(N·d)
#   7 条无所谓；100 万条 × 512 维 = 每次查询 5 亿次乘加，秒级都够呛。
#
# 生产方案：HNSW 索引（分层导航小世界图）
#   把向量组织成一张"高速公路 + 普通道路"的分层图，
#   查询时从顶层高速层快速逼近目标区域，再逐层细化，
#   近似最近邻复杂度 O(log N)，召回率 95%+，毫秒级返回。
#   pgvector、Milvus、Qdrant、ES 8.x 的 kNN 全用它。
#
# 代价：近似——可能漏掉个别真邻居。这就是"召回率"一词的来源。
#
# 你机器上的 pgvector 切换路径（Docker 正常后）：
#   1. docker compose up -d postgres   # compose 文件已配好 5433 端口
#   2. 建表语句几乎一样，只是 embedding 列类型是 vector(512)
#      且多一行：CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);
#   3. 检索 SQL：ORDER BY embedding <=> %s LIMIT %s
#      参考 app/rag/retriever.py 里的 vector_search()，可直接对照。

conn.close()
print("\n数据库文件仍在，程序退出后数据不丢——下节课直接基于它做问答闭环。")
