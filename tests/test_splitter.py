"""分块器单元测试：纯函数，不依赖数据库/LLM，最快最稳。

运行：.venv/Scripts/python.exe -m pytest tests/test_splitter.py -v
"""

from app.rag.splitter import (
    Chunk,
    count_tokens,
    hierarchical_split,
    merge_to_size,
    split_by_sentence,
)


# ---------- count_tokens ----------
class TestCountTokens:
    def test_中文按字计数(self):
        assert count_tokens("你好世界") == 4

    def test_英文按四字符折算(self):
        # 8 个英文字符 // 4 = 2
        assert count_tokens("abcdefgh") == 2

    def test_中英混合(self):
        # 2 个中文 + 8 个英文(//4=2) = 4
        assert count_tokens("你好abcdefgh") == 4

    def test_空字符串为零(self):
        assert count_tokens("") == 0


# ---------- split_by_sentence ----------
class TestSplitBySentence:
    def test_按句末标点切分且保留标点(self):
        sents = split_by_sentence("第一句。第二句！第三句？")
        assert sents == ["第一句。", "第二句！", "第三句？"]

    def test_过滤空白片段(self):
        sents = split_by_sentence("只有一句。\n\n  \n")
        assert sents == ["只有一句。"]

    def test_空文本返回空列表(self):
        assert split_by_sentence("   ") == []


# ---------- merge_to_size ----------
class TestMergeToSize:
    def test_块数与内容完整性(self):
        sentences = ["甲" * 30 + "。", "乙" * 30 + "。", "丙" * 30 + "。"]
        chunks = merge_to_size(sentences, target_size=40, overlap=0)
        # 每句 31 token，40 的容量一块装不下两句，应切成 3 块
        assert len(chunks) == 3
        # 拼回去内容不丢
        assert "".join(chunks).replace("。", "") == "甲" * 30 + "乙" * 30 + "丙" * 30
    def test_overlap_产生重叠内容(self):
        sentences = ["甲" * 20 + "。", "乙" * 20 + "。", "丙" * 20 + "。"]
        chunks = merge_to_size(sentences, target_size=25, overlap=15)
        # 有 overlap 时块数 >= 无 overlap；且第二块开头应包含上一块末尾的句子
        assert len(chunks) >= 2
        assert "甲" in chunks[1]  # 第一句作为重叠被带进了第二块

    def test_单句超长不产生空块(self):
        # 单句 50 token 超过 target_size=20，也必须被完整收下，不能切出空字符串
        chunks = merge_to_size(["超长句" * 20 + "。"], target_size=20)
        assert all(c.strip() != "" for c in chunks)
        assert len(chunks) == 1


# ---------- hierarchical_split 父子分块（核心） ----------
class TestHierarchicalSplit:
    def test_包含父子两级(self):
        text = "句子甲。句子乙。句子丙。句子丁。句子戊。" * 5
        chunks = hierarchical_split(text, parent_size=60, child_size=25, overlap=5)
        levels = {c.level for c in chunks}
        assert levels == {1, 2}

    def test_parent没有父指针_child都有(self):
        text = "句子甲。句子乙。句子丙。句子丁。句子戊。" * 5
        chunks = hierarchical_split(text, parent_size=60, child_size=25, overlap=5)
        parents = [c for c in chunks if c.level == 1]
        children = [c for c in chunks if c.level == 2]
        assert all(p.parent_index is None for p in parents)
        assert all(c.parent_index is not None for c in children)

    def test_child的父指针指向真实存在的parent(self):
        text = "句子甲。句子乙。句子丙。句子丁。句子戊。" * 5
        chunks = hierarchical_split(text, parent_size=60, child_size=25, overlap=5)
        parent_indices = [i for i, c in enumerate(chunks) if c.level == 1]
        children = [c for c in chunks if c.level == 2]
        # parent_index 是"parent 在 parent 序列中的序号"，序号范围必须合法
        parent_count = len(parent_indices)
        assert all(0 <= c.parent_index < parent_count for c in children)

    def test_child文本是parent的子片段(self):
        """分层分块的不变量：任何 child 文本都必须包含在某个 parent 内。"""
        text = "句子甲。句子乙。句子丙。句子丁。句子戊。" * 5
        chunks = hierarchical_split(text, parent_size=60, child_size=25, overlap=5)
        parent_texts = [c.content for c in chunks if c.level == 1]
        children = [c for c in chunks if c.level == 2]
        for child in children:
            assert any(child.content in p for p in parent_texts), child.content

    def test_返回Chunk对象(self):
        chunks = hierarchical_split("测试文本。")
        assert all(isinstance(c, Chunk) for c in chunks)
