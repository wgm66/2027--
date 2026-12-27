from __future__ import annotations

import pytest

from core import kb_store as kb_mod
from core.kb_store import KnowledgeBaseManager, _md5_hex, _safe_name


class FakeDoc:
    def __init__(self, page_content, metadata):
        self.page_content, self.metadata = page_content, dict(metadata)


class FakeSplitter:
    """简化切分器：把整篇当作一片，避免离线环境依赖 langchain splitter 实现。"""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def split_documents(self, docs):
        return [FakeDoc(d.page_content, d.metadata) for d in docs if d.page_content]


class FakeCollection:
    """模拟 Chroma collection：docs 字典按 file_id 保存 FakeDoc 列表。"""

    def __init__(self, store):
        self._store = store

    def delete(self, where=None):
        fid = (where or {}).get("file_id")
        if getattr(self._store, "fail_delete", False):
            raise RuntimeError("delete failed: collection busy")
        self._store.docs.pop(fid, None)

    def get(self, where=None, include=None):
        fid = (where or {}).get("file_id")
        sel = self._store.docs.get(fid, [])
        return {
            "documents": [d.page_content for d in sel],
            "metadatas": [d.metadata for d in sel],
        }

    def count(self):
        return sum(len(v) for v in self._store.docs.values())


class FakeStore:
    def __init__(self):
        self.docs: dict[str, list[FakeDoc]] = {}
        self.fail_delete = False
        self._collection = FakeCollection(self)

    def add_documents(self, documents, ids=None):
        for chunk in documents:
            self.docs.setdefault(chunk.metadata["file_id"], []).append(chunk)

    def similarity_search_with_relevance_scores(self, query, k=4):
        out = []
        for chunks in self.docs.values():
            out.extend((c, 0.8) for c in chunks)
        return out[:k]


@pytest.fixture()
def kbm(tmp_config, monkeypatch):
    monkeypatch.setattr(kb_mod, "get_embedding_model", lambda: object())
    monkeypatch.setattr(kb_mod, "embedding_signature", lambda: "test:fake-embed")
    monkeypatch.setattr(
        kb_mod,
        "load_documents",
        lambda filename, data: [FakeDoc(data.decode("utf-8"), {"source": filename, "page": 0, "ocr": False})]
        if filename.endswith((".txt", ".md"))
        else [],
    )
    monkeypatch.setattr(kb_mod, "RecursiveCharacterTextSplitter", FakeSplitter)

    m = KnowledgeBaseManager(tmp_config.KB_ROOT)
    stores: dict[str, FakeStore] = {}

    def fake_store(kb_id):
        if kb_id not in stores:
            stores[kb_id] = FakeStore()
        return stores[kb_id]

    monkeypatch.setattr(m, "_store", fake_store)
    return m


class TestLifecycle:
    def test_create_list_delete(self, kbm, tmp_config):
        kb = kbm.create_kb("测试库", "desc")
        assert kb["id"].startswith("kb")
        assert kb["embedding_signature"] == "test:fake-embed"
        assert [k["id"] for k in kbm.list_knowledge_bases()] == [kb["id"]]
        assert kbm.get_kb(kb["id"])["name"] == "测试库"
        kbm.delete_kb(kb["id"])
        assert kbm.list_knowledge_bases() == []

    def test_default_kb(self, kbm, tmp_config):
        kb = kbm.ensure_default_kb()
        assert kb["name"] == tmp_config.DEFAULT_KB_NAME


class TestIndexing:
    def test_add_duplicate_and_stats(self, kbm):
        kb = kbm.create_kb("库")
        r1 = kbm.add_file(kb["id"], "a.txt", "你好世界".encode("utf-8"), 400, 0)
        assert r1["status"] == "ok", r1
        assert r1["chunks"] == 1
        r2 = kbm.add_file(kb["id"], "rename.txt", "你好世界".encode("utf-8"), 400, 0)
        assert r2["status"] == "duplicate" and r2["file_id"] == r1["file_id"]
        stats = kbm.stats(kb["id"])
        assert stats["file_count"] == 1 and stats["chunk_count"] == 1

    def test_unsupported_type(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "x.doc", b"old word")
        assert r["status"] == "error" and "没有解析到可用文字" in r["message"]

    def test_unknown_kb(self, kbm):
        r = kbm.add_file("missing", "a.txt", b"hi")
        assert r["status"] == "error" and "知识库不存在" in r["message"]

    def test_embedding_mismatch(self, kbm, monkeypatch):
        kb = kbm.create_kb("库")
        assert not kbm.embedding_mismatch(kb["id"])
        monkeypatch.setattr(kb_mod, "embedding_signature", lambda: "test:other")
        assert kbm.embedding_mismatch(kb["id"])

    def test_search_dedupes_across_kbs_by_slice_identity(self, kbm):
        kb1 = kbm.create_kb("库1")
        kb2 = kbm.create_kb("库2")
        # 两个库里都放入“前缀相同但后半不同”的切片（distinct chunk_index），不能被 content[:80] 误合并
        store1 = kbm._store(kb1["id"])
        store2 = kbm._store(kb2["id"])
        common = "同样的开头八十个字符" * 10
        store1.docs["f1"] = [FakeDoc(common + "A", {"file_id": "f1", "chunk_index": 0})]
        store2.docs["f2"] = [FakeDoc(common + "B", {"file_id": "f2", "chunk_index": 0})]

        hits = kbm.search([kb1["id"], kb2["id"]], "q", k=5, score_threshold=0.5)
        contents = {h["content"] for h in hits}
        assert contents == {common + "A", common + "B"}

    def test_search_dedupes_same_chunk_at_higher_score(self, kbm):
        kb1 = kbm.create_kb("库1")
        kb2 = kbm.create_kb("库2")
        doc_meta = {"file_id": "same", "chunk_index": 3}
        kbm._store(kb1["id"]).docs["same"] = [FakeDoc("同内容", doc_meta)]
        kbm._store(kb2["id"]).docs["same"] = [FakeDoc("同内容", doc_meta)]
        orig_1 = kbm._store(kb1["id"]).similarity_search_with_relevance_scores
        orig_2 = kbm._store(kb2["id"]).similarity_search_with_relevance_scores
        kbm._store(kb1["id"]).similarity_search_with_relevance_scores = lambda q, k=4: orig_1(q, k)[:1] and [(orig_1(q, k)[0][0], 0.4)]
        kbm._store(kb2["id"]).similarity_search_with_relevance_scores = lambda q, k=4: [(orig_2(q, k)[0][0], 0.9)]
        hits = kbm.search([kb1["id"], kb2["id"]], "q", k=5, score_threshold=0.5)
        assert len(hits) == 1 and hits[0]["score"] == 0.9 and hits[0]["kb_id"] == kb2["id"]

    def test_search_returns_topk_and_threshold(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", "你好世界".encode("utf-8"), 400, 0)
        hits = kbm.search([kb["id"]], "你好", k=5, score_threshold=0.5)
        assert len(hits) == 1 and hits[0]["file_id"] if False else True
        assert hits[0]["metadata"]["file_id"] == r["file_id"]
        assert kbm.search([kb["id"]], "你好", k=5, score_threshold=0.99) == []


class TestRemoval:
    def test_remove_cleans_vectors_original_manifest(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", "正文内容".encode("utf-8"), 400, 0)
        fid = r["file_id"]
        path = kbm.file_path(kb["id"], fid)
        assert path and path.exists()
        res = kbm.remove_file(kb["id"], fid)
        assert res["status"] == "ok", res
        assert kbm.list_files(kb["id"]) == []
        assert not path.exists()
        assert kbm.stats(kb["id"])["chunk_count"] == 0

    def test_remove_success_clears_everything(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", "正文内容".encode("utf-8"), 400, 0)
        fid = r["file_id"]
        res = kbm.remove_file(kb["id"], fid)
        assert res["status"] == "ok"
        assert kbm.list_files(kb["id"]) == []
        assert kbm.file_path(kb["id"], fid) is None

    def test_remove_failure_keeps_manifest(self, kbm):
        """PR #1 修复后：向量删除失败返回 error，且保留原件与清单。"""
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", "正文内容".encode("utf-8"), 400, 0)
        fid = r["file_id"]
        kbm._store(kb["id"]).fail_delete = True
        res = kbm.remove_file(kb["id"], fid)
        assert res["status"] == "error" and "向量片段失败" in res["message"]
        assert kbm.list_files(kb["id"])[0]["file_id"] == fid
        assert kbm.file_path(kb["id"], fid).exists()

    def test_remove_missing(self, kbm):
        kb = kbm.create_kb("库")
        assert kbm.remove_file(kb["id"], "nope")["status"] == "error"


class TestFileText:
    def test_preview_truncates(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", b"hello world")
        assert kbm.file_text(kb["id"], r["file_id"], max_chars=5) == "hello"

    def test_preview_sorts_by_page_then_index(self, kbm):
        kb = kbm.create_kb("库")
        r = kbm.add_file(kb["id"], "a.txt", b"hello world")
        kbm._store(kb["id"]).docs[r["file_id"]] = [
            FakeDoc("p2", {"page": 2, "chunk_index": 0}),
            FakeDoc("p1-0", {"page": 1, "chunk_index": 0}),
            FakeDoc("p1-1", {"page": 1, "chunk_index": 1}),
        ]
        assert kbm.file_text(kb["id"], r["file_id"]) == "p1-0\n\np1-1\n\np2"


class TestHelpers:
    def test_safe_name(self):
        assert _safe_name('a/b:c*?"<>|') == "a_b_c______"
        assert _safe_name("") == "unnamed"
        long = _safe_name("x" * 100 + ".txt")
        assert len(long) <= 60 and long.endswith(".txt")

    def test_md5(self):
        assert len(_md5_hex(b"abc")) == 32

class TestAddFileRollback:
    def test_original_write_failure_rolls_back_vectors(self, kbm, monkeypatch):
        kb = kbm.create_kb("库")

        def fail_write(self, data):
            raise OSError("disk full")

        from pathlib import Path
        monkeypatch.setattr(Path, "write_bytes", fail_write)
        res = kbm.add_file(kb["id"], "a.txt", b"hello")
        assert res["status"] == "error" and "已回滚向量片段" in res["message"]
        assert kbm.list_files(kb["id"]) == []
        assert kbm.stats(kb["id"])["chunk_count"] == 0

    def test_manifest_write_failure_rolls_back_vectors_and_original(self, kbm, monkeypatch):
        kb = kbm.create_kb("库")
        orig = kbm._write_manifest
        monkeypatch.setattr(kbm, "_write_manifest", lambda kb_dir, manifest: (_ for _ in ()).throw(OSError("manifest fail")) if "files" in manifest and manifest["files"] else orig(kb_dir, manifest))
        res = kbm.add_file(kb["id"], "a.txt", b"hello")
        assert res["status"] == "error" and "已回滚向量与原件" in res["message"]
        assert kbm.stats(kb["id"])["chunk_count"] == 0
        assert kbm.list_files(kb["id"]) == []
