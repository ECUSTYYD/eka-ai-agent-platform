"""分层分块器（Parent-Child Chunking）。

核心思想：
- child（小，~200 token）：用于向量检索，粒度细、命中率高
- parent（大，~800 token）：用于喂给 LLM，上下文完整、回答质量好
检索用 child 命中，再通过 parent_index 找回 parent 回答。
"""

import re
from dataclasses import dataclass

@dataclass
class Chunk:
    """一个分块。"""
    content: str                        # 文本内容
    level: int                          # 1=parent 大块，2=child 小块
    parent_index: int | None = None     # child 专属：所属 parent 的序号
    token_count: int = 0                # 估算的 token 数

def count_tokens(text: str) -> int:
    """粗略估算 token：中文 1 字 ≈ 1 token，英文/数字 4 字符 ≈ 1 token。"""
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - chinese
    return chinese + other // 4

def split_by_sentence(text: str) -> list[str]:
    """按句末标点切句，标点保留在句尾，保证每句语义完整。"""
    parts = re.split(r"(?<=[。！？.!?])\s*", text)
    return [s.strip() for s in parts if s.strip()]

def merge_to_size(
    sentences: list[str],
    target_size: int,
    overlap: int = 0,
) -> list[str]:
    """把句子贪心合并成不超过 target_size 的块，块间保留 overlap 大小的重叠。"""
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        t = count_tokens(sent)
        # 当前块装不下这句了 -> 封箱
        if current_tokens + t > target_size and current:
            chunks.append("".join(current))

            # 从上一块末尾保留几句话作为下一块开头（重叠窗口）
            kept: list[str] = []
            kept_tokens = 0
            if overlap > 0:
                for s in reversed(current):
                    kept.insert(0, s)
                    kept_tokens += count_tokens(s)
                    if kept_tokens >= overlap:
                        break
            current, current_tokens = kept, kept_tokens

        current.append(sent)
        current_tokens += t

    if current:
        chunks.append("".join(current))
    return chunks

def hierarchical_split(
    text: str,
    parent_size: int = 800,
    child_size: int = 200,
    overlap: int = 30,
) -> list[Chunk]:
    """分层分块主函数：先切 parent，再把每个 parent 切成 child。"""
    sentences = split_by_sentence(text)

    # 第一步：全文句子合并成 parent 大块
    parent_texts = merge_to_size(sentences, parent_size, overlap)

    result: list[Chunk] = []
    for parent_idx, parent_text in enumerate(parent_texts):
        # parent 本身也要存（检索命中后要取它喂 LLM）
        result.append(Chunk(
            content=parent_text,
            level=1,
            parent_index=None,
            token_count=count_tokens(parent_text),
        ))

        # 第二步：把这个 parent 内部再切成 child 小块
        parent_sentences = split_by_sentence(parent_text)
        child_texts = merge_to_size(parent_sentences, child_size, overlap // 2)

        for child_text in child_texts:
            result.append(Chunk(
                content=child_text,
                level=2,
                parent_index=parent_idx,      # 记住"我属于哪个 parent"
                token_count=count_tokens(child_text),
            ))

    return result