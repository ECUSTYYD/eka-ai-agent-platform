"""文档解析器：把不同格式的文件统一解析成纯文本。

支持 .txt / .md / .pdf / .docx / .html，输出干净的纯文本，
后续交给 splitter 分块。

为什么需要解析层？
  RAG 的输入是真实世界的文件（合同 PDF、制度 Word、网页 HTML），
  它们是带格式/标签/二进制结构的，不能直接切块，必须先"降维"成纯文本。

工程边界（面试可以主动讲）：
  - pypdf 只能提取"文字层"，扫描版 PDF（整页是图片）需要 OCR（如 PaddleOCR）
  - 表格、图片、排版信息在纯文本化后会丢失，复杂版式要用专门的版面分析
"""

import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


def parse_file(file_path: str | Path) -> str:
    """根据后缀分派到对应解析器，返回清洗后的纯文本。

    这是"策略模式"的朴素形态：一个统一入口 + 一组按类型选择的具体实现。
    新增格式只需加一个 _parse_xxx 并在此分派，调用方代码不变。
    """
    path = Path(file_path)
    suffix = path.suffix.lower()            # 小写化：.PDF 和 .pdf 一视同仁

    if suffix in (".txt", ".md"):
        text = _parse_text(path)
    elif suffix == ".pdf":
        text = _parse_pdf(path)
    elif suffix == ".docx":
        text = _parse_docx(path)
    elif suffix in (".html", ".htm"):
        text = _parse_html(path)
    else:
        # 未知格式不直接抛错：降级按纯文本读，尽量让流程继续（容错优先）
        text = _parse_text(path)

    return _clean_text(text)


def _parse_text(path: Path) -> str:
    """纯文本 / Markdown 直接读。

    errors="ignore"：遇到个别非 UTF-8 字节跳过而不是整个文件崩掉，
    牺牲极少数乱码字符，换取入库流程不被一个坏文件中断。
    """
    return path.read_text(encoding="utf-8", errors="ignore")


def _parse_pdf(path: Path) -> str:
    """提取 PDF 文字层，逐页拼接。扫描件（图片）此路不通，需要 OCR。"""
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        # extract_text() 可能返回 None（纯图片页），用 or "" 兜底
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _parse_docx(path: Path) -> str:
    """提取 Word 段落文本。

    注意 import 写在函数内（延迟导入）：python-docx 只在真遇到 .docx 时才加载，
    不用它的请求不必承担其导入开销，也避免"没装该库时整个模块 import 失败"。
    """
    from docx import Document

    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def _parse_html(path: Path) -> str:
    """剥掉 HTML 标签，只留可见文本。

    生产环境还应先删除 <script>/<style>，避免把 JS/CSS 代码当正文入库。
    """
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()                       # 直接从解析树移除脚本和样式
    return soup.get_text(separator="\n", strip=True)


def _clean_text(text: str) -> str:
    """统一收尾：把连续空行/多余空白压成规范形态。

    PDF、HTML 提取出来的文本常有大量空行、行尾空格、不间断空格（\\u3000/\\xa0），
    不清洗会产生很多"空白 chunk"和错误的 token 估算。
    """
    text = text.replace("\u3000", " ").replace("\xa0", " ")   # 中文/网页全角空格
    text = re.sub(r"[ \t]+", " ", text)                        # 多个空格/Tab 合一
    lines = [line.strip() for line in text.splitlines()]       # 每行去首尾空白
    text = "\n".join(line for line in lines if line)           # 丢弃纯空白行
    return text.strip()
