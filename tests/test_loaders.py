from __future__ import annotations

import io

import pytest

from core import loaders


class TestTextDecode:
    def test_utf8(self):
        assert loaders.load_documents("a.txt", "中文".encode("utf-8"))[0].page_content == "中文"

    def test_utf8_bom(self):
        # 修复后：utf-8-sig 优先解析，BOM 被剥离
        docs = loaders.load_documents("a.txt", "中文".encode("utf-8-sig"))
        assert docs[0].page_content == "中文"

    def test_gbk(self):
        docs = loaders.load_documents("a.txt", "中文内容".encode("gbk"))
        assert docs[0].page_content == "中文内容"

    def test_markdown_same_as_text(self):
        docs = loaders.load_documents("a.md", b"# Head\nbody")
        assert docs[0].page_content.startswith("# Head")

    def test_metadata(self):
        d = loaders.load_documents("a.txt", b"hello")[0]
        assert d.metadata["source"] == "a.txt" and d.metadata["page"] == 0

    def test_empty_returns_empty(self):
        assert loaders.load_documents("a.txt", b"   \n") == []


class TestUnsupported:
    def test_doc_raises(self):
        with pytest.raises(ValueError, match="不支持的文件类型"):
            loaders.load_documents("old.doc", b"x")

    def test_no_extension_raises(self):
        with pytest.raises(ValueError):
            loaders.load_documents("noext", b"x")


class TestPdf:
    def test_pdf_uses_reader_pages(self, monkeypatch):
        class FakePage:
            def __init__(self, t):
                self.t = t

            def extract_text(self):
                return self.t

        class FakeReader:
            def __init__(self, stream):
                self.pages = [FakePage("第一页完整文字"), FakePage("第二页也有文字")]

        monkeypatch.setattr(loaders, "PdfReader", FakeReader)
        docs = loaders.load_documents("x.pdf", b"%PDF-fake")
        assert [d.metadata["page"] for d in docs] == [1, 2]
        assert docs[0].page_content == "第一页完整文字"
        assert docs[0].metadata["ocr"] is False

    def test_empty_pdf_page_skipped_when_ocr_disabled(self, monkeypatch, tmp_config):
        class FakePage:
            def __init__(self, t):
                self.t = t

            def extract_text(self):
                return self.t

        class FakeReader:
            def __init__(self, stream):
                self.pages = [FakePage(""), FakePage("有内容的第二页")]

        monkeypatch.setattr(loaders, "PdfReader", FakeReader)
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", False)
        docs = loaders.load_documents("x.pdf", b"%PDF-fake")
        assert len(docs) == 1 and docs[0].metadata["page"] == 2


pytestmark = pytest.mark.unit

class TestDocxReal:
    def test_build_and_parse_docx(self, tmp_path):
        import docx
        from io import BytesIO

        from core import loaders

        d = docx.Document()
        d.add_paragraph("第一段")
        t = d.add_table(rows=1, cols=2)
        t.cell(0, 0).text = "A"
        t.cell(0, 1).text = "B"
        d.add_paragraph("结尾段")
        buf = BytesIO()
        d.save(buf)
        docs = loaders.load_documents("t.docx", buf.getvalue())
        assert len(docs) == 1
        content = docs[0].page_content
        assert "第一段" in content and "A | B" in content and "结尾段" in content
        assert docs[0].metadata["page"] == 0

    def test_empty_docx(self):
        import docx
        from io import BytesIO

        from core import loaders

        buf = BytesIO()
        docx.Document().save(buf)
        assert loaders.load_documents("empty.docx", buf.getvalue()) == []
