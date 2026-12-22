"""第 2 课：文档分块（Chunking）。

纯 Python 实现，不依赖任何第三方库——分块的本质就是字符串处理。
看完这课你会理解：langchain 的 TextSplitter 底层干的就是这些事。
"""

import re

# ========== ① 读文档 ==========
# encoding="utf-8" 必须写，否则 Windows 上中文会乱码
text = open("lessons/data/handbook.txt", encoding="utf-8").read()

# ========== ② 按句子切分 ==========
# 正则含义：在 。！？.!? 这些句末标点后面切开
# (?<=...) 是"后行断言"：标点本身保留在句子里，不被吃掉
#
# 为什么按句子切，而不是每 200 字硬切一刀？
#   硬切会把"入职满三年享有十天年" | "假" 从中间砍断，
#   两个 chunk 各自语义残缺，向量化后谁都检索不准。
sentences = re.split(r"(?<=[。！？.!?])\s*", text)
sentences = [s.strip() for s in sentences if s.strip()]  # 去掉空串

# ========== ③ 估算 token 数 ==========
def count_tokens(t: str) -> int:
    """粗略估算：中文 1 字 ≈ 1 token，英文/数字 4 字符 ≈ 1 token。

    精确计数要用 tiktoken（按具体模型的词表算），
    但分块只需要"大概多大"，近似值足够。
    """
    chinese = len(re.findall(r"[\u4e00-\u9fff]", t))
    return chinese + (len(t) - chinese) // 4

# ========== ④ 核心：把句子合并成块 ==========
def split_chunks(sentences: list[str], chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """
    chunk_size: 每块的目标 token 数
    overlap:    相邻两块之间重叠的 token 数
    """
    chunks, current, current_tokens = [], [], 0

    for sent in sentences:
        t = count_tokens(sent)

        # 当前块装不下这句了 → 封箱，开新箱
        if current_tokens + t > chunk_size and current:
            chunks.append("".join(current))

            # overlap：把上一块末尾的几句话，复制到下一块开头
            # 为什么？边界处的句子往往"一半在A块一半在B块"，
            # 重叠能保证任何一块单独看都不缺上下文。
            kept, kept_tokens = [], 0
            for s in reversed(current):
                kept.insert(0, s)
                kept_tokens += count_tokens(s)
                if kept_tokens >= overlap:
                    break
            current, current_tokens = kept, kept_tokens

        current.append(sent)
        current_tokens += t

    if current:  # 别忘了最后一块
        chunks.append("".join(current))
    return chunks

# ========== ⑤ 跑起来，逐块打印 ==========
chunks = split_chunks(sentences, chunk_size=100, overlap=20)

print(f"全文约 {count_tokens(text)} tokens，切成 {len(chunks)} 块\n")
for i, c in enumerate(chunks):
    print(f"--- chunk {i}（{count_tokens(c)} tokens）---")
    print(c)
    print()
