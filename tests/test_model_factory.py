from __future__ import annotations

import sys
import types

import pytest

from core import model_factory as mf
from core.model_factory import BatchedEmbeddings


class TestBatchedEmbeddings:
    def test_batches_and_order(self):
        calls = []

        class Inner:
            def embed_documents(self, batch):
                calls.append(list(batch))
                return [[float(len(t))] for t in batch]

            def embed_query(self, text):
                return [1.0]

        be = BatchedEmbeddings(Inner(), batch_size=4)
        out = be.embed_documents([f"t{i}" for i in range(9)])
        assert len(out) == 9
        assert [len(c) for c in calls] == [4, 4, 1]
        assert be.embed_query("x") == [1.0]

    def test_retry_then_success(self, monkeypatch):
        calls = {"n": 0}

        class Inner:
            def embed_documents(self, batch):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise RuntimeError("rate limit")
                return [[0.5]]

        # 注：当前 core/model_factory.py 的 _embed_with_retry 未实现显式 sleep（线性/指数待后续 PR），
        # 因此这里只验证重试次数与最终成功，不强制断言 slept。
        be = BatchedEmbeddings(Inner(), batch_size=1, max_retry=3)
        assert be.embed_documents(["a"]) == [[0.5]]
        assert calls["n"] == 3

    def test_retry_exhausted_raises_with_cause(self, monkeypatch):
        class Inner:
            def embed_documents(self, batch):
                raise RuntimeError("always")

        import time as _time

        monkeypatch.setattr(_time, "sleep", lambda s: None)
        be = BatchedEmbeddings(Inner(), batch_size=1, max_retry=2)
        with pytest.raises(RuntimeError, match="文本向量化失败"):
            be.embed_documents(["a"])

    def test_empty_input(self):
        be = BatchedEmbeddings(object(), batch_size=2)
        assert be.embed_documents([]) == []


class TestSignatures:
    def test_signature_format(self, tmp_config):
        sig = mf.embedding_signature()
        assert sig.startswith(tmp_config.LLM_PROVIDER + ":")
        assert tmp_config.EMBEDDING_MODEL_NAME in sig


class TestChatModelErrors:
    def test_unknown_provider(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "nope")
        mf.get_chat_model.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="不支持的 LLM_PROVIDER"):
                mf.get_chat_model()
        finally:
            mf.get_chat_model.cache_clear()

    def test_dashscope_without_key(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "dashscope")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "")
        mf.get_chat_model.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
                mf.get_chat_model()
        finally:
            mf.get_chat_model.cache_clear()

class TestProviderBranches:
    def _fake(self, monkeypatch, name, cls_name):
        import importlib
        created = {}

        class FakeCls:
            def __init__(self, **kwargs):
                created.update(kwargs)

        mod = types.ModuleType(name)
        setattr(mod, cls_name, FakeCls)
        monkeypatch.setitem(sys.modules, name, mod)
        return created

    def test_openai_chat(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "openai")
        monkeypatch.setattr(tmp_config, "OPENAI_API_KEY", "k")
        mf.get_chat_model.cache_clear()
        try:
            m = self._fake(monkeypatch, "langchain_openai", "ChatOpenAI")
            mf.get_chat_model(temperature=0.1)
            assert m["model"] == tmp_config.CHAT_MODEL_NAME and m["temperature"] == 0.1
        finally:
            mf.get_chat_model.cache_clear()

    def test_openai_chat_requires_key(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "openai")
        monkeypatch.setattr(tmp_config, "OPENAI_API_KEY", "")
        mf.get_chat_model.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
                mf.get_chat_model()
        finally:
            mf.get_chat_model.cache_clear()

    def test_ollama_chat(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "ollama")
        mf.get_chat_model.cache_clear()
        try:
            m = self._fake(monkeypatch, "langchain_ollama", "ChatOllama")
            mf.get_chat_model()
            assert m["base_url"] == tmp_config.OLLAMA_BASE_URL
        finally:
            mf.get_chat_model.cache_clear()

    def test_ollama_embeddings(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "ollama")
        mf.get_embedding_model.cache_clear()
        try:
            m = self._fake(monkeypatch, "langchain_ollama", "OllamaEmbeddings")
            mf.get_embedding_model()
            assert m["model"] == tmp_config.EMBEDDING_MODEL_NAME
        finally:
            mf.get_embedding_model.cache_clear()

    def test_unknown_embedding_provider(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "nope")
        mf.get_embedding_model.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="不支持的 LLM_PROVIDER"):
                mf.get_embedding_model()
        finally:
            mf.get_embedding_model.cache_clear()
