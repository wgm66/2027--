"""report_pdf 模块离线测试（真实 reportlab，不联网）。"""
from __future__ import annotations

import pytest

from core import report_pdf as rp

pytestmark = pytest.mark.unit


class TestPdfGeneration:
    def test_bytes_pdf_header(self):
        data = rp.markdown_to_pdf_bytes("# 标题\n\n正文内容", "测试报告")
        assert isinstance(data, (bytes, bytearray))
        assert data[:5] == b"%PDF-"
        assert len(data) > 1000

    def test_chinese_markdown_syntax(self):
        md = "\n".join(
            [
                "# 报告标题",
                "## 第一节",
                "正文 **加粗** 与 *斜体* 与 `code` 与 $\\delta x \\approx \\frac{D}{2}$",
                "- 列表一",
                "  - 子项",
                "1. 有序",
                "> 引用",
                "```python",
                "print('hi')",
                "```",
                "| 项 | 值 |",
                "|---|---|",
                "| 模型 | qwen-max |",
                "---",
            ]
        )
        data = rp.markdown_to_pdf_bytes(md, "综合")
        assert data[:5] == b"%PDF-"

    def test_empty_content(self):
        data = rp.markdown_to_pdf_bytes("", "")
        assert data[:5] == b"%PDF-"


class TestFiles:
    def test_markdown_to_pdf_creates_file(self, tmp_config):
        out = rp.markdown_to_pdf("# 标题\n正文", "报告", tmp_config.REPORT_DIR)
        assert out.exists() and out.suffix == ".pdf"
        assert out.parent == tmp_config.REPORT_DIR
        assert out.read_bytes()[:5] == b"%PDF-"

    def test_unsafe_title_sanitized(self, tmp_config):
        out = rp.markdown_to_pdf("正文", 'a/b:c*?"<>|', tmp_config.REPORT_DIR)
        assert out.exists()
        assert "/" not in out.name and ":" not in out.name and "?" not in out.name

    def test_safe_filename(self):
        assert rp._safe_filename('报告/标题:1*?') == "报告_标题_1__"
        assert rp._safe_filename("") == "报告"


class TestInline:
    def test_escapes_xml(self):
        out = rp._inline("a < b & c > d")
        assert "&lt;" in out and "&amp;" in out and "&gt;" in out

    def test_latex_plain(self):
        out = rp._inline(r"$\delta x \approx \frac{D}{2}$")
        assert "\\" not in out and "δ" in out and "≈" in out
