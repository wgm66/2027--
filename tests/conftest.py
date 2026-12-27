"""pytest 公共夹具：离线、临时目录、伪外部依赖（不触网、不需要 API Key）。"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / 'rag_demo1'
PROJECT_ROOT = ROOT


def _stub_third_party() -> None:
    """在真实依赖不可用的离线环境里，为 core 模块导入所需的第三方库提供最小桩。

    只在真实包不存在（或设置 RAG_TEST_STUB=1）时安装桩，避免掩盖环境损坏。
    """
    force = os.environ.get("RAG_TEST_STUB") == "1"

    def need(name: str) -> bool:
        if force:
            return True
        try:
            importlib.import_module(name)
            return False
        except Exception:
            return True

    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0]

    class FakePromptTemplate:
        def __init__(self, template):
            self.template = template

        @classmethod
        def from_template(cls, template):
            return cls(template)

        def format(self, **kwargs):
            return self.template.format(**kwargs)

        def __or__(self, other):
            return _make_chain(self, other)

        def __ror__(self, other):
            # 支持测试里写 `prompt | FakeModel`，其中 prompt 在右侧
            return _make_chain_with_model(other, self)

    def _as_chainable(obj):
        """让测试里传入的假 ChatModel 支持 `| parser` 管道。"""
        if not hasattr(obj, "__or__") or getattr(obj.__or__, "__self__", None) is None:
            try:
                obj.__or__ = lambda other: other
            except Exception:
                pass
        return obj

    class FakeOutputParser:
        _is_parser = True

        @classmethod
        def from_template(cls, template):
            cls.last_template = template
            return cls()

        def invoke(self, value):
            return value

        def __or__(self, other):
            return other

    class FakeChain:
        """支持 `prompt | model | parser` 与 `prompt | parser` 两种管道。"""

        def __init__(self, prompt, model_or_parser, parser=None):
            if parser is None and not hasattr(model_or_parser, "invoke") or (
                model_or_parser is not None and parser is None and getattr(model_or_parser, "_is_parser", False)
            ):
                self.prompt, self.model, self.parser = prompt, None, model_or_parser
            else:
                self.prompt, self.model, self.parser = prompt, model_or_parser, parser

        def __or__(self, other):
            # 支持 `prompt | model | parser` 与 `prompt | parser` 两种管道
            if getattr(other, "_is_parser", False):
                return FakeChain(self.prompt, self.model, other)
            return other

        def invoke(self, values):
            filled = self.prompt.format(**values)
            if self.model is not None and self.parser is not None:
                return self.parser.invoke(self.model.invoke(filled))
            if self.model is not None:
                return self.model.invoke(filled)
            return self.parser.invoke(filled)

    def _make_chain(prompt, other):
        if isinstance(other, FakeChain):
            return FakeChain(prompt, other.model, other.parser)
        return FakeChain(prompt, None, other)

    # 供测试里自行 mock 的聊天模型使用（prompt | FakeModel 时先存模型，再接 parser）
    def _make_chain_with_model(prompt, model):
        if not hasattr(model, "__or__"):
            model.__or__ = lambda other: other
        return FakeChain(prompt, model, None)

    if need("langchain_core"):
        lc = types.ModuleType("langchain_core")
        emb = types.ModuleType("langchain_core.embeddings")
        emb.Embeddings = FakeEmbeddings
        docs = types.ModuleType("langchain_core.documents")

        class Document(dict):
            def __init__(self, page_content="", metadata=None):
                super().__init__(page_content=page_content, metadata=metadata or {})

            @property
            def page_content(self):
                return self["page_content"]

            @property
            def metadata(self):
                return self["metadata"]

        docs.Document = Document
        prompts = types.ModuleType("langchain_core.prompts")
        prompts.PromptTemplate = FakePromptTemplate
        parsers = types.ModuleType("langchain_core.output_parsers")
        parsers.StrOutputParser = FakeOutputParser
        messages = types.ModuleType("langchain_core.messages")
        messages.AIMessage = object
        tools = types.ModuleType("langchain_core.tools")
        tools.tool = lambda f: f
        for mod, name in [
            (lc, "langchain_core"),
            (emb, "langchain_core.embeddings"),
            (docs, "langchain_core.documents"),
            (prompts, "langchain_core.prompts"),
            (parsers, "langchain_core.output_parsers"),
            (messages, "langchain_core.messages"),
            (tools, "langchain_core.tools"),
        ]:
            sys.modules[name] = mod
        lc.embeddings = emb
        lc.documents = docs
        lc.prompts = prompts
        lc.output_parsers = parsers

    if need("dotenv"):
        m = types.ModuleType("dotenv")
        m.load_dotenv = lambda *a, **k: None
        sys.modules["dotenv"] = m

    if need("langchain_chroma"):
        m = types.ModuleType("langchain_chroma")

        class Chroma:
            def __init__(self, **kwargs):
                self._kwargs = kwargs

        m.Chroma = Chroma
        sys.modules["langchain_chroma"] = m

    if need("langchain_text_splitters"):
        m = types.ModuleType("langchain_text_splitters")

        class RecursiveCharacterTextSplitter:
            def __init__(self, **kwargs):
                self._kwargs = kwargs

            def split_documents(self, docs):
                return list(docs)

        m.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
        sys.modules["langchain_text_splitters"] = m

    if need("pypdf"):
        m = types.ModuleType("pypdf")

        class PdfReader:
            def __init__(self, stream):
                self.pages = []

        m.PdfReader = PdfReader
        sys.modules["pypdf"] = m

    if need("langchain_text_splitters") or "langchain_core" in sys.modules:
        pass


_stub_third_party()

# 让测试可直接 import config / core.*
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def tmp_config(tmp_path, monkeypatch):
    """把 config 的所有路径重定向到临时目录，避免污染工作区。"""
    import config

    for name, sub in [
        ("DATA_DIR", "data"),
        ("KB_ROOT", "data/knowledge_bases"),
        ("REPORT_DIR", "data/reports"),
        ("HISTORY_DIR", "chat_history"),
        ("ARCHIVE_DIR", "chat_history/archive"),
        ("LOG_DIR", "logs"),
    ]:
        p = tmp_path / sub
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, p)
    monkeypatch.setattr(config, "PROMPT_DIR", ROOT / "prompts")
    # 离线默认：不启用 OCR，避免真实访问 DashScope
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    return config
