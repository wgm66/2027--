"""core/agent.py 离线测试：mock create_agent 与知识库，不联网。"""
from __future__ import annotations

import pytest

from core import agent as agent_mod
from langchain_core.messages import AIMessage

pytestmark = pytest.mark.unit


class FakeStreamAgent:
    def __init__(self, events):
        self.events = events

    def stream(self, inputs, stream_mode=None):
        yield from self.events


class FakeManager:
    def __init__(self, kbs=None):
        self.kbs = kbs or [{"id": "kb1", "name": "库"}]

    def list_knowledge_bases(self):
        return list(self.kbs)

    def get_kb(self, kb_id):
        return next((k for k in self.kbs if k["id"] == kb_id), None)

    def stats(self, kb_id):
        return {"file_count": 1, "chunk_count": 2}

    def list_files(self, kb_id):
        return [{"filename": "a.pdf", "size": 2048, "chunks": 2, "uploaded_at": "2026-01-01"}]


def make_agent(monkeypatch, events):
    monkeypatch.setattr(agent_mod, "create_agent", lambda **kwargs: FakeStreamAgent(events))
    monkeypatch.setattr(agent_mod, "get_chat_model", lambda: object())
    a = agent_mod.KnowledgeAgent()
    return a


class TestStreamEvents:
    def test_delta_and_done(self, monkeypatch, tmp_config):
        chunk = AIMessage(content="你好")
        final = AIMessage(content="完整回答")
        events = [
            ("messages", (types_chunk("ai", "你好"), {})),
            ("values", {"messages": [final]}),
        ]
        a = make_agent(monkeypatch, events)
        out = list(a.stream_events("问题", kb_ids=["kb1"]))
        kinds = [e["type"] for e in out]
        assert "delta" in kinds
        assert out[-1]["type"] == "done" and out[-1]["text"] == "完整回答"
        assert a.last_sources == [] and a.last_reports == []

    def test_tool_call_emits_tool_and_reset(self, monkeypatch, tmp_config):
        class ToolChunk:
            type = "ai"
            tool_call_chunks = [{"id": "c1", "name": "search_knowledge_base"}]
            content = ""

        class ToolCallMsg(AIMessage):
            tool_calls: list = [{"id": "c1", "name": "search_knowledge_base", "args": {}}]

        events = [
            ("messages", (types_chunk("ai", "试着回答"), {})),
            ("messages", (ToolChunk(), {})),
            ("values", {"messages": [ToolCallMsg(content="")]}),
            ("values", {"messages": [FakeToolMsg()]}),
            ("values", {"messages": [AIMessage(content="最终答复")]}),
        ]
        a = make_agent(monkeypatch, events)
        out = list(a.stream_events("问题", kb_ids=["kb1"]))
        kinds = [e["type"] for e in out]
        assert "tool" in kinds and "reset" in kinds
        assert out[-1]["type"] == "done" and out[-1]["text"] == "最终答复"

    def test_history_not_mutated(self, monkeypatch, tmp_config):
        captured = {}

        class CaptureAgent:
            def stream(self, inputs, stream_mode=None):
                captured.update(inputs)
                return iter(())

        monkeypatch.setattr(agent_mod, "create_agent", lambda **kwargs: CaptureAgent())
        monkeypatch.setattr(agent_mod, "get_chat_model", lambda: object())
        a = agent_mod.KnowledgeAgent()
        history = [{"role": "user", "content": "历史"}]
        list(a.stream_events("新问题", history=history, kb_ids=["kb1"]))
        assert captured["messages"] == [{"role": "user", "content": "历史"}, {"role": "user", "content": "新问题"}]
        assert history == [{"role": "user", "content": "历史"}]

    def test_ctx_cleared_each_turn(self, monkeypatch, tmp_config):
        events = [("values", {"messages": [AIMessage(content="答")]})]
        a = make_agent(monkeypatch, events)
        agent_mod._CTX["reports"] = ["old.pdf"]
        agent_mod._CTX["sources"] = [{"filename": "x"}]
        agent_mod._CTX["kb_ids"] = ["old"]
        list(a.stream_events("q", kb_ids=["new"]))
        assert agent_mod._CTX["kb_ids"] == ["new"]
        assert agent_mod._CTX["sources"] == []
        assert agent_mod._CTX["reports"] == []


class FakeToolMsg:
    type = "tool"
    content = ""


def types_chunk(type_, content):
    class Chunk:
        pass

    c = Chunk()
    c.type = type_
    c.content = content
    c.tool_call_chunks = None
    c.tool_calls = None
    return c


class TestTools:
    def test_list_knowledge_files(self, monkeypatch, tmp_config):
        monkeypatch.setattr(agent_mod, "get_kb_manager", lambda: FakeManager())
        agent_mod._CTX["kb_ids"] = ["kb1"]
        txt = agent_mod.list_knowledge_files.func()
        assert "a.pdf" in txt and "文件 1 个" in txt

    def test_list_no_kb(self, monkeypatch, tmp_config):
        monkeypatch.setattr(agent_mod, "get_kb_manager", lambda: FakeManager(kbs=[]))
        agent_mod._CTX["kb_ids"] = []
        assert "没有选中" in agent_mod.list_knowledge_files.func()

    def test_datetime(self):
        out = agent_mod.get_current_datetime.func()
        assert "星期" in out and "年" in out

    def test_cross_search_no_kb(self, monkeypatch, tmp_config):
        # get_kb_manager 在函数内重新导入自 core.kb_store，需 monkeypatch 源模块
        from core import kb_store as kb_mod
        monkeypatch.setattr(kb_mod, "get_kb_manager", lambda: FakeManager(kbs=[]))
        assert "还没有任何知识库" in agent_mod.search_all_knowledge_bases.func("q")

    def test_current_search_no_kb(self, monkeypatch, tmp_config):
        agent_mod._CTX["kb_ids"] = []
        assert "当前没有选中" in agent_mod.search_knowledge_base.func("q")

    def test_search_uses_rag_and_collects_sources(self, monkeypatch, tmp_config):
        class FakeRag:
            def __init__(self):
                pass

            def answer(self, query, kb_ids, k=None):
                return {"answer": "答案", "sources": [{"index": 1, "location": "a.pdf 第1页", "score": 0.8, "snippet": "s"}], "hit_count": 1}

        monkeypatch.setattr(agent_mod, "RagService", FakeRag)
        agent_mod._CTX["kb_ids"] = ["kb1"]
        agent_mod._CTX["sources"] = []
        out = agent_mod.search_knowledge_base.func("q")
        assert "答案" in out and "a.pdf" in out
        assert len(agent_mod._CTX["sources"]) == 1

    def test_dedupe_sources(self):
        s = agent_mod.KnowledgeAgent._dedupe_sources(
            [
                {"filename": "a", "page": 1, "snippet": "x" * 50, "score": 0.4, "index": 0},
                {"filename": "a", "page": 1, "snippet": "x" * 50, "score": 0.9, "index": 0},
                {"filename": "b", "page": 1, "snippet": "y", "score": 0.2, "index": 0},
            ]
        )
        assert len(s) == 2
        assert s[0]["score"] == 0.9 and s[0]["index"] == 1

    def test_generate_report_no_kb(self, monkeypatch, tmp_config):
        agent_mod._CTX["kb_ids"] = []
        assert "无法生成报告" in agent_mod.generate_report_pdf.func("t")
