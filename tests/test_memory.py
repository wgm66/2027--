from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from core import memory as mem_mod
from core.memory import ChatMemory


class FakeModel:
    """可配置的假聊天模型，记录调用，不触网。"""

    def __init__(self, reply="摘要正文", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def invoke(self, prompt):
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("offline failure")
        return type("R", (), {"content": self.reply})()


@pytest.fixture()
def memory(tmp_path, monkeypatch, tmp_config):
    monkeypatch.setattr(mem_mod, "get_chat_model", lambda temperature=None: FakeModel())
    return ChatMemory("t1")


class TestPersistence:
    def test_add_and_reload(self, tmp_path, monkeypatch, tmp_config):
        monkeypatch.setattr(mem_mod, "get_chat_model", lambda temperature=None: FakeModel())
        m = ChatMemory("persist")
        m.add("user", "你好")
        m.add("assistant", "您好", {"sources": []})
        again = ChatMemory("persist")
        assert [x["content"] for x in again.all_messages()] == ["你好", "您好"]
        assert again.all_messages()[1]["sources"] == []

    def test_corrupted_file_falls_back(self, tmp_config):
        p = Path(tmp_config.HISTORY_DIR) / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        m = ChatMemory("bad")
        assert m.all_messages() == []
        assert m.data["summary"] == ""


class TestCompression:
    def test_should_compress_by_count(self, memory):
        for i in range(17):
            memory.add("user", f"q{i}")
        assert memory.should_compress()

    def test_should_compress_by_chars(self, memory):
        memory.add("user", "x" * 4001)
        assert memory.should_compress()

    def test_no_compress_under_threshold(self, memory):
        memory.add("user", "hi")
        assert memory.compress() is None
        assert memory.compress(force=True) is None  # 消息数 <= KEEP_RECENT

    def test_compress_keeps_recent_and_archives_old(self, memory, tmp_config):
        for i in range(20):
            memory.add("user", f"问题{i}")
        info = memory.compress(force=True)
        assert info["compressed_messages"] == 14
        assert len(memory.all_messages()) == 6
        archives = list(Path(tmp_config.ARCHIVE_DIR).glob("*.gz"))
        assert len(archives) == 1
        rows = [json.loads(line) for line in gzip.open(archives[0], "rt", encoding="utf-8")]
        assert len(rows) == 14 and rows[0]["content"] == "问题0"

    def test_summary_capped(self, memory, monkeypatch):
        monkeypatch.setattr(mem_mod, "get_chat_model", lambda temperature=None: FakeModel("S" * 1000))
        memory.data["summary"] = ""
        memory.data["messages"] = [{"role": "user", "content": f"q{i}"} for i in range(12)]
        memory.compress(force=True)
        # PR #1 修复后：摘要长度统一限制在 SUMMARY_MAX_CHARS 以内
        assert len(memory.data["summary"]) <= tmp_config_summary_cap()
        assert memory.data["compress_count"] == 1


def tmp_config_summary_cap():
    import config
    return config.SUMMARY_MAX_CHARS


class TestSummarizeFallback:
    def test_failure_keeps_old_summary_prefix(self, monkeypatch, tmp_config):
        # PR #1 修复后：失败时保留旧摘要前缀并尽量留住新对话，总长 <= 2*SUMMARY_MAX_CHARS
        monkeypatch.setattr(mem_mod, "get_chat_model", lambda temperature=None: FakeModel(fail=True))
        m = ChatMemory("fb")
        old = "旧摘要" * 60
        out = m._summarize(old, "新对话" * 200)
        assert out.startswith("旧摘要"[:100])
        assert "新对话" in out
        assert len(out) <= tmp_config_summary_cap() * 2

    def test_failure_without_old_summary(self, monkeypatch, tmp_config):
        monkeypatch.setattr(mem_mod, "get_chat_model", lambda temperature=None: FakeModel(fail=True))
        m = ChatMemory("fb2")
        out = m._summarize("", "D" * 2000)
        assert out.endswith("D" * 100)
        assert len(out) <= tmp_config_summary_cap() * 2


class TestArchive:
    def test_archive_creates_gzip_file(self, memory, tmp_config):
        msgs = [{"role": "user", "content": "x" * 50}]
        p = memory._archive(msgs)
        assert p.exists() and p.suffix == ".gz"
        assert json.loads(gzip.open(p, "rt", encoding="utf-8").readline())["content"] == "x" * 50

    def test_cleanup_by_age(self, memory, tmp_config):
        import config
        archive_dir = Path(tmp_config.ARCHIVE_DIR)
        old = archive_dir / "old.jsonl.gz"
        new = archive_dir / "new.jsonl.gz"
        for p in (old, new):
            p.write_bytes(b"x")
        import os, time
        past = time.time() - (config.ARCHIVE_RETENTION_DAYS + 1) * 86400
        os.utime(old, (past, past))
        memory._cleanup_archives()
        assert not old.exists() and new.exists()


class TestDisplayClear:
    def test_clear_display_keeps_summary(self, memory, tmp_config):
        for i in range(4):
            memory.add("user", f"第{i}条")
        info = memory.clear_display_keep_memory()
        assert info["cleared"] == 4
        assert memory.all_messages() == []
        assert memory.data["summary"]
        assert memory.data["compress_count"] == 1
        assert list(Path(tmp_config.ARCHIVE_DIR).glob("*.gz"))
        assert memory.clear_display_keep_memory()["cleared"] == 0

    def test_history_for_model_budget(self, memory, monkeypatch):
        import config
        monkeypatch.setattr(config, "MEMORY_PROMPT_CHAR_BUDGET", 50)
        for i in range(5):
            memory.add("user", "a" * 20)
        history = memory.history_for_model()
        assert sum(len(m["content"]) for m in history) <= 50
        assert history[-1]["content"] == "a" * 20

class TestMoreMemory:
    def test_clear(self, memory):
        memory.add("user", "x")
        memory.data["summary"] = "s"
        memory.clear()
        assert memory.all_messages() == [] and memory.data["summary"] == ""

    def test_restore_archive_and_missing(self, memory, tmp_path):
        p = memory._archive([{"role": "user", "content": "hi"}])
        restored = memory.restore_archive(p)
        assert restored == [{"role": "user", "content": "hi"}]
        assert memory.restore_archive(tmp_path / "nope.gz") == []

    def test_same_second_archive_unique(self, memory):
        p1 = memory._archive([{"role": "user", "content": "a"}])
        p2 = memory._archive([{"role": "user", "content": "b"}])
        assert p1 != p2 and p2.name.endswith("_1.jsonl.gz")

    def test_history_includes_summary(self, memory):
        memory.data["summary"] = "摘要"
        h = memory.history_for_model()
        assert h[0]["role"] == "user" and "摘要" in h[0]["content"] and h[1]["role"] == "assistant"

    def test_clear_display_long_summary_recompressed(self, memory, monkeypatch):
        memory.data["summary"] = "旧"
        memory.add("user", "新对话")

        def fake_sum(a, b):
            return "X" * 700

        monkeypatch.setattr(memory, "_summarize", fake_sum)
        info = memory.clear_display_keep_memory()
        assert info["cleared"] == 1 and len(memory.data["summary"]) <= tmp_config_summary_cap()

    def test_compress_returns_none_no_older(self, memory):
        memory.data["messages"] = [{"role": "user", "content": str(i)} for i in range(6)]
        assert memory.compress(force=True) is None
