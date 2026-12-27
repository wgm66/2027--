from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st

from core import utils


class TestContentToText:
    def test_none_and_str(self):
        assert utils.content_to_text(None) == ""
        assert utils.content_to_text("abc") == "abc"

    def test_list_of_parts(self):
        assert utils.content_to_text([{"type": "text", "text": "A"}, "B", {"content": "C"}] ) == "ABC"

    def test_other(self):
        assert utils.content_to_text(123) == "123"


class TestHumanSize:
    @pytest.mark.parametrize(
        "n,expect",
        [(0, "0 B"), (1023, "1023 B"), (1024, "1.0 KB"), (1536, "1.5 KB"), (1024 ** 2, "1.0 MB")],
    )
    def test_units(self, n, expect):
        assert utils.human_size(n) == expect


class TestPdfIntent:
    @pytest.mark.parametrize(
        "text",
        ["把上面的内容导出成PDF", "给我一个pdf文件", "生成报告并另存为 PDF", "导出报告"],
    )
    def test_export_request_true(self, text):
        assert utils.is_pdf_export_request(text)

    @pytest.mark.parametrize("text", ["不用导出pdf", "不要生成PDF", "取消导出", "你好"])
    def test_export_request_false(self, text):
        assert not utils.is_pdf_export_request(text)

    @pytest.mark.parametrize("text", ["要", "好的", "可以", "导出", "输出pdf", "是的，导出吧"])
    def test_confirm_true(self, text):
        assert utils.is_export_confirm(text)

    @pytest.mark.parametrize("text", ["不要", "算了", "今天天气怎么样", ""])
    def test_confirm_false(self, text):
        assert not utils.is_export_confirm(text)

    @pytest.mark.parametrize("text", ["导出pdf", "把上面这份导出成pdf", "PDF", "帮我导出pdf文件"])
    def test_export_command_true(self, text):
        assert utils.is_export_command(text)

    @pytest.mark.parametrize("text", ["输出贪吃蛇的代码pdf", "把资料整理成报告pdf", "你好", "导出pdf 怎么做"])
    def test_export_command_false(self, text):
        assert not utils.is_export_command(text)


class TestClearCommand:
    @pytest.mark.parametrize("text", ["清屏", "清空聊天窗", "清除聊天框", "clc", "cls", "clear", "clc一下", "清理屏幕"])
    def test_clear_true(self, text):
        assert utils.is_clear_command(text)

    @pytest.mark.parametrize("text", ["请问这个 clear 函数怎么用", "怎么样才能清理界面", "我需要清除聊天记录吗？"])
    def test_clear_false(self, text):
        assert not utils.is_clear_command(text)


class TestExportTarget:
    def test_skips_clarification(self):
        msgs = [
            {"role": "assistant", "content": "这是一段很长的实质回答" * 5},
            {"role": "assistant", "content": "您似乎想要导出一个 PDF 文件，请补充说明需要哪一段内容。"},
        ]
        pick = utils.pick_export_target(msgs)
        assert "实质回答" in pick["content"]

    def test_skips_short(self):
        msgs = [{"role": "assistant", "content": "短"}, {"role": "assistant", "content": "x" * 80}]
        assert utils.pick_export_target(msgs)["content"].startswith("x")

    def test_none(self):
        assert utils.pick_export_target([]) is None


class TestMathNormalize:
    def test_convert_delimiters(self):
        assert utils.normalize_math_markdown(r"\(a^2+b^2\)") == "$a^2+b^2$"
        assert utils.normalize_math_markdown(r"\[E=mc^2\]") == "$$E=mc^2$$"

    def test_bare_latex_wrapped(self):
        out = utils.normalize_math_markdown(r"（\delta x \approx \frac{D}{2}）")
        assert "$" in out and "\\delta" in out

    def test_already_wrapped_unchanged(self):
        txt = "结果是 $a+b$"
        assert utils.normalize_math_markdown(txt) == txt

    def test_code_untouched(self):
        txt = "```\n\\alpha\n```"
        assert utils.normalize_math_markdown(txt) == txt


class TestLatexToPlain:
    def test_symbols_and_frac(self):
        out = utils.latex_to_plain(r"$\delta x \approx \frac{D}{2}$")
        assert "δ" in out and "≈" in out and "/" in out and "\\" not in out

    def test_no_backslash_left(self):
        out = utils.latex_to_plain(r"$\frac{a+b}{c} \leq \sqrt {x^2}$")
        assert "\\" not in out

    def test_plain_text_untouched(self):
        assert utils.latex_to_plain("普通文本 123") == "普通文本 123"

    @settings(max_examples=30, deadline=None)
    @given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=40))
    def test_never_raises(self, text):
        utils.latex_to_plain(text)
        utils.normalize_math_markdown(text)
