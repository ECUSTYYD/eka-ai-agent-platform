"""第 3 课：Embedding——把文字变成向量。

第 2 课我们把文档切成了 chunk。但计算机不懂中文，怎么知道
"入职满三年有几天年假" 和 "年假天数根据工龄计算" 说的是一回事？

答案：Embedding 模型把每段文字压缩成一个固定长度的数字数组（向量），
语义越接近的文字，向量在空间里的距离越近。

这节课你会亲眼看到：
  query 和正确答案的相似度 >> 和无关 chunk 的相似度
这就是 RAG 检索能工作的根本原因。
"""

import math
import re

from sentence_transformers import SentenceTransformer

# ========== ① 加载 Embedding 模型 ==========
# bge-small-zh-v1.5：智源（BAAI）开源的中文向量模型，2400万参数，约 100MB
# 面试常问：为什么用 BGE 而不是 OpenAI embedding？
#   1. 本地跑，零调用成本、零网络延迟、数据不出内网（金融/政企刚需）
#   2. 中文效果在 C-MTEB 榜单上同级别领先
#   3. small 版本 CPU 就能跑，适合个人项目；生产可换 bge-large
#
# 第一次加载会从本地 models/ 目录读（模型已提前下载好）
print("加载模型中（CPU 上约几秒）...")
model = SentenceTransformer("models/bge-small-zh-v1.5")

# ========== ② 复用第 2 课的分块逻辑 ==========
# 真实项目里会把 splitter 抽成公共模块（参考 app/rag/splitter.py），
# 课程里直接复制简化版，保持每课自包含、能独立跑。
text = open("lessons/data/handbook.txt", encoding="utf-8").read()
sentences = re.split(r"(?<=[。！？.!?])\s*", text)
sentences = [s.strip() for s in sentences if s.strip()]


def count_tokens(t: str) -> int:
    chinese = len(re.findall(r"[一-鿿]", t))
    return chinese + (len(t) - chinese) // 4


def split_chunks(sents: list[str], chunk_size: int = 100, overlap: int = 20) -> list[str]:
    chunks, current, cur_tokens = [], [], 0
    for s in sents:
        t = count_tokens(s)
        if cur_tokens + t > chunk_size and current:
            chunks.append("".join(current))
            kept, kept_tokens = [], 0
            for x in reversed(current):
                kept.insert(0, x)
                kept_tokens += count_tokens(x)
                if kept_tokens >= overlap:
                    break
            current, cur_tokens = kept, kept_tokens
        current.append(s)
        cur_tokens += t
    if current:
        chunks.append("".join(current))
    return chunks


chunks = split_chunks(sentences)
print(f"共 {len(chunks)} 个 chunk，开始编码...\n")

# ========== ③ 编码：文字 → 向量 ==========
# model.encode 把每段文字变成一个向量。
# bge-small-zh 输出 512 维，即每段文字 = 512 个浮点数
# normalize_embeddings=True：把向量长度归一化为 1
#   归一化后，余弦相似度 = 向量点积，计算更快（面试细节点）
chunk_vecs = model.encode(chunks, normalize_embeddings=True)

print(f"每个 chunk 被编码成 {chunk_vecs.shape[1]} 维向量")
print(f"示例（chunk 0 的前 5 维）: {chunk_vecs[0][:5].round(4)}\n")

# ========== ④ 提问并编码 query ==========
# 注意：query 里根本没有"年假天数根据工龄计算"这几个字，
# 如果语义检索有效，它照样能命中第二章的 chunk。
query = "入职满三年有几天年假"
query_vec = model.encode(query, normalize_embeddings=True)

# ========== ⑤ 余弦相似度排序 ==========
def cosine_sim(a, b) -> float:
    """余弦相似度：cos(θ) = (a·b) / (|a||b|)

    值域 [-1, 1]，越接近 1 语义越像。
    因为向量已归一化（|a|=|b|=1），分母为 1，只剩点积。
    """
    return sum(x * y for x, y in zip(a, b))


scores = [(i, cosine_sim(query_vec, vec)) for i, vec in enumerate(chunk_vecs)]
scores.sort(key=lambda x: x[1], reverse=True)  # 相似度从高到低排

# ========== ⑥ 看结果：语义检索真的有效吗？==========
print(f"query: {query}\n")
print("相似度排行榜（只看前 3 名 + 最后 1 名）：")
for rank, (i, s) in enumerate(scores[:3]):
    print(f"  TOP{rank + 1}  相似度 {s:.4f}  chunk{i}: {chunks[i][:38]}...")
last_i, last_s = scores[-1]
print(f"  倒数第1 相似度 {last_s:.4f}  chunk{last_i}: {chunks[last_i][:38]}...")

# ========== ⑦ 观察与思考 ==========
# 跑完后留意两件事：
# 1. TOP1 是不是"年假天数根据工龄计算"那块？相似度是否明显领先？
#    → 是，说明 embedding 抓住了"问工龄↔答年假规则"的语义关联
# 2. 倒数 chunk（通常是报销/远程办公）相似度是不是只有 0.3 左右？
#    → 0.3 和 0.7 的差距就是检索质量的来源
#
# 这就是 RAG 的第一性原理：
#   检索 = 把 query 和文档放进同一个向量空间，找最近的邻居
# 第 4 课我们把这些向量存进 pgvector 数据库，用索引实现毫秒级检索。
