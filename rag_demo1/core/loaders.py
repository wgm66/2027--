"""
文档解析
------------------------------------------------------------------
零基础说明：
  用户上传的是 PDF / Word / TXT，程序读不懂这些二进制格式，必须先"抽文字"。
  这个文件就是把各种格式统一成 LangChain 的 Document 对象：
      Document(page_content="正文文字", metadata={"source": "文件名", "page": 3})
  后面的切块、向量化、检索都在 Document 上做，所以格式差异只在这里处理一次。
"""
from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader

import config


def _decode_text(data: bytes) -> str:
    """
    文本文件编码不确定，挨个试：
      utf-8      —— 最常见的国际编码
      utf-8-sig  —— 带 BOM 头的 utf-8（Windows 记事本另存有时会加）
      gbk/gb18030—— 中文 Windows 老文件常见编码
    全都失败就用 utf-8 强制解码（个别乱码也比报错退出好）。
    """
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _load_pdf(data: bytes, filename: str) -> list[Document]:
    """
    PDF 按页解析，页码写进 metadata，回答时才能标"第几页"。

    扫描件怎么办：
      先正常抽文字，某一页几乎抽不出字（少于 OCR_MIN_TEXT_CHARS 个字符），
      就认为是"扫描页/图片页"，对这一页单独做一次云端 OCR，把识别结果补回来。
      电子版 PDF 每页都有字，因此一页 OCR 都不会触发，不产生额外费用。
    """
    reader = PdfReader(BytesIO(data))
    page_texts: dict[int, str] = {}

    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        page_texts[index] = text.strip()

    # ---- 找出需要 OCR 的页 ----
    empty_pages = [i for i, text in page_texts.items() if len(text) < config.OCR_MIN_TEXT_CHARS]
    ocr_pages_done: set[int] = set()

    if empty_pages:
        from core import ocr       # 延迟导入：没装 OCR 依赖时也不影响普通解析

        if ocr.is_available():
            targets = empty_pages[: config.OCR_MAX_PAGES]
            results = ocr.ocr_pdf_pages(data, [p - 1 for p in targets], config.OCR_DPI)
            for zero_based, text in results.items():
                page_no = zero_based + 1
                if text.strip():
                    page_texts[page_no] = text.strip()
                    ocr_pages_done.add(page_no)

    docs: list[Document] = []
    for page_no in sorted(page_texts):
        text = page_texts[page_no]
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": page_no,
                    "ocr": page_no in ocr_pages_done,   # 标记这页是 OCR 来的，方便界面统计
                },
            )
        )
    return docs


def _load_docx(data: bytes, filename: str) -> list[Document]:
    """
    Word 文档解析。注意顺序：正文里的段落和表格是交替出现的，
    所以这里按"文档 XML 子节点的原始顺序"遍历，避免所有表格被堆到文末。
    """
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(BytesIO(data))
    pieces: list[str] = []

    for child in document.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            text = Paragraph(child, document).text.strip()
            if text:
                pieces.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    pieces.append(" | ".join(cells))     # 表格一行压成"单元格 | 单元格"

    content = "\n".join(pieces).strip()
    if not content:
        return []
    # Word 没有稳定的页码概念，page 记 0，界面显示时省略页码
    return [Document(page_content=content, metadata={"source": filename, "page": 0})]


def _load_text(data: bytes, filename: str) -> list[Document]:
    content = _decode_text(data).strip()
    if not content:
        return []
    return [Document(page_content=content, metadata={"source": filename, "page": 0})]


def load_documents(filename: str, data: bytes) -> list[Document]:
    """
    统一入口：按扩展名选择解析器。
    解析不出文字时返回空列表，由上层决定提示"该文件没有可用文本"（扫描版 PDF 常见）。
    """
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if suffix == "pdf":
        return _load_pdf(data, filename)
    if suffix == "docx":
        return _load_docx(data, filename)
    if suffix in ("txt", "md"):
        return _load_text(data, filename)

    raise ValueError(
        f"不支持的文件类型：.{suffix}。目前支持 PDF、Word(.docx)、TXT、Markdown。"
        f"如果你的 Word 是老版 .doc，请先用 Word 另存为 .docx。"
    )


if __name__ == "__main__":
    # 自测：直接读 rag_3 里那个 PDF 验证解析是否正常
    from pathlib import Path
    sample = Path(r"D:\2027大挑\rag\rag_3\data\扫地机器人100问.pdf")
    if sample.exists():
        docs = load_documents(sample.name, sample.read_bytes())
        print(f"解析到 {len(docs)} 页，第一页前 120 字：")
        print(docs[0].page_content[:120] if docs else "（无内容）")
