from __future__ import annotations

import pytest

from core import rag_service as rs_mod
from core.rag_service import RagService

pytestmark = pytest.mark.unit


class _Parser:
    def invoke(self, value):
        # 真实 StrOutputParser 会取 AIMessage.content；这里直接返回字符串内容
        return getattr(value, "content", value)


class _SeqPrompt:
    """`prompt | model | parser` 的最小序列桩：跳过真实 LangChain 依赖。"""

    def __or__(self, other):
        return _SeqChain(self, other)


class _SeqChain:
    def __init__(self, prompt, model):
        self.prompt, self.model = prompt, model

    def __or__(self, parser):
        return _SeqDone(self.model, parser)

    def invoke(self, values):
        return self.model.invoke(values)


class _SeqDone:
    def __init__(self, model, parser):
        self.model, self.parser = model, parser

    def invoke(self, values):
        return self.parser.invoke(self.model.invoke(values))


class FakeKB:
    def __init__(self, hits):
        self.hits = hits

    def search(self, kb_ids, query, k=None):
        return self.hits[: (k or len(self.hits))]


def make_hits():
    return [
        {"content": "片段A" * 100, "metadata": {"filename": "a.pdf", "page": 2}, "score": 0.9},
        {"content": "片段B" * 100, "metadata": {"filename": "b.docx", "page": 0}, "score": 0.5},
    ]


class TestBuildContext:
    def test_budget_and_sources(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "MAX_CONTEXT_CHARS", 500)
        monkeypatch.setattr(tmp_config, "MAX_SNIPPET_CHARS", 1200)
        svc = RagService.__new__(RagService)
        ctx, sources = svc.build_context(make_hits())
        assert sources and all("location" in s for s in sources)
        assert len(ctx) <= 500
        assert "第2页" in ctx or "第2页" in sources[0]["location"]

    def test_skips_when_budget_too_small(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "MAX_CONTEXT_CHARS", 10)
        svc = RagService.__new__(RagService)
        ctx, sources = svc.build_context(make_hits())
        assert ctx == "" and sources == []

    def test_truncates_long_hit_with_budget(self, monkeypatch, tmp_config):
        # 预算放不下整段长资料时截断本段，而不是 break 导致后续整体被跳过
        monkeypatch.setattr(tmp_config, "MAX_SNIPPET_CHARS", 1200)
        monkeypatch.setattr(tmp_config, "MIN_SNIPPET_KEEP", 20)
        monkeypatch.setattr(tmp_config, "MAX_CONTEXT_CHARS", 100)
        long_hit = {"content": "A" * 400, "metadata": {"filename": "long.txt", "page": 1}, "score": 0.9}
        short_hit = {"content": "SHORT", "metadata": {"filename": "short.txt", "page": 2}, "score": 0.8}
        svc = RagService.__new__(RagService)
        ctx, sources = svc.build_context([long_hit, short_hit])
        assert len(ctx) <= 100
        assert [s["filename"] for s in sources] == ["long.txt"]
        assert sources[0]["snippet"].endswith("……（后文略）")

    def test_short_hit_survives_after_a_too_big_hit(self, monkeypatch, tmp_config):
        # 第一段连最小正文都放不下时跳过，第二段短资料仍应保留（旧实现会 break 直接丢弃）
        monkeypatch.setattr(tmp_config, "MAX_SNIPPET_CHARS", 120)
        monkeypatch.setattr(tmp_config, "MIN_SNIPPET_KEEP", 2)
        monkeypatch.setattr(tmp_config, "MAX_CONTEXT_CHARS", 60)
        # 把首段 header 做得很长，使首段剩余预算 < MIN_KEEP 被跳过；预算仍够放第二段短资料
        huge = {"content": "X" * 400, "metadata": {"filename": "a" * 60 + ".txt", "page": 1}, "score": 0.95}
        short = {"content": "OK", "metadata": {"filename": "s.txt", "page": 1}, "score": 0.4}
        svc = RagService.__new__(RagService)
        ctx, sources = svc.build_context([huge, short])
        assert len(ctx) <= 60
        assert [s["filename"] for s in sources] == ["s.txt"]
        assert "OK" in ctx

    def test_snippet_truncation(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "MAX_SNIPPET_CHARS", 5)
        svc = RagService.__new__(RagService)
        ctx, sources = svc.build_context(make_hits()[:1])
        # 单条超过 MAX_SNIPPET_CHARS 会截断到该上限（预算充足时）
        assert sources[0]["snippet"].startswith("片段A片段") and len(sources[0]["snippet"]) <= 5


class TestAnswer:
    def test_no_hits_refuses_without_model(self, monkeypatch, tmp_config):
        called = {"n": 0}

        def fake_model(*a, **k):
            called["n"] += 1
            return None

        monkeypatch.setattr(rs_mod, "get_chat_model", fake_model)
        svc = RagService.__new__(RagService)
        svc.kb = FakeKB([])
        res = svc.answer("任意问题", ["kb1"])
        assert res["hit_count"] == 0 and res["sources"] == []
        assert "未检索到" in res["answer"]
        assert called["n"] == 0

    def test_with_hits_invokes_chain(self, monkeypatch, tmp_config):
        class FakeModel:
            def invoke(self, prompt):
                return type("R", (), {"content": "  答案（来源：a.pdf 第2页） "})()

        monkeypatch.setattr(rs_mod, "get_chat_model", lambda temperature=None: FakeModel())
        from langchain_core.prompts import PromptTemplate

        svc = RagService.__new__(RagService)
        svc.kb = FakeKB(make_hits())
        svc.summarize_prompt = _SeqPrompt()
        # 替换 rs_mod.StrOutputParser 桩为返回 .content 的解析器
        import core.rag_service as _rs

        monkeypatch.setattr(_rs, "StrOutputParser", lambda: _Parser())
        res = svc.answer("问题", ["kb1"])
        assert res["hit_count"] == 2 and len(res["sources"]) == 2
        assert res["answer"].startswith("答案")
