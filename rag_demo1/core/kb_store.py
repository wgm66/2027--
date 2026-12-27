"""
多知识库存储层
------------------------------------------------------------------
零基础说明：
  "知识库"在本地就是一个文件夹，里面放三样东西：
     chroma/        向量数据库（切块的文字 + 对应的向量，重启不丢）
     files/         上传文件的原件副本（方便日后下载核对）
     manifest.json  清单：这个库叫什么、有哪些文件、每个文件多少块、什么时候传的
  删库 = 删文件夹，切库 = 换文件夹，库与库之间物理隔离，互不污染。

  同一份文件重复上传会被跳过：先算文件 MD5（文件内容的"指纹"，
  内容一样指纹就一样），再和清单里的比对。
"""
import gc
import hashlib
import json
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

import config
from core.loaders import load_documents
from core.model_factory import embedding_signature, get_embedding_model
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _md5_hex(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _safe_name(name: str, max_len: int = 60) -> str:
    """把文件名里 Windows 不允许的字符换掉，防止存盘失败。"""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", name).strip() or "unnamed"
    if len(cleaned) > max_len:
        stem, dot, suffix = cleaned.rpartition(".")
        cleaned = (stem[: max_len - len(suffix) - 1] + dot + suffix) if dot else cleaned[:max_len]
    return cleaned


class KnowledgeBaseManager:
    """知识库管理器：建库、入库、删文件、检索、统计都从这里进。"""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.KB_ROOT)
        self.root.mkdir(parents=True, exist_ok=True)
        self._stores: dict[str, Chroma] = {}     # 缓存已打开的向量库，避免反复建连接

    # ---------------- 库的增删查 ----------------
    def list_knowledge_bases(self) -> list[dict]:
        """扫描根目录，把每个库的清单读出来（最新的排在前面）。"""
        kbs: list[dict] = []
        for kb_dir in self.root.iterdir():
            if not kb_dir.is_dir():
                continue
            manifest = self._read_manifest(kb_dir)
            if manifest:
                kbs.append(manifest)
        kbs.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return kbs

    def get_kb(self, kb_id: str) -> dict | None:
        manifest = self._read_manifest(self._kb_dir(kb_id))
        return manifest

    def create_kb(self, name: str, description: str = "") -> dict:
        name = (name or "").strip() or "未命名知识库"
        # 库 id 只用英文字母数字：Chroma 的 collection 名称不允许中文
        kb_id = "kb" + datetime.now().strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:4]
        kb_dir = self._kb_dir(kb_id)
        (kb_dir / "chroma").mkdir(parents=True, exist_ok=True)
        (kb_dir / "files").mkdir(parents=True, exist_ok=True)

        manifest = {
            "id": kb_id,
            "name": name,
            "description": description,
            "created_at": _now(),
            "updated_at": _now(),
            "embedding_signature": embedding_signature(),
            "files": {},
        }
        self._write_manifest(kb_dir, manifest)
        return manifest

    def ensure_default_kb(self) -> dict:
        """首次启动时若一个库都没有，自动建一个默认库，免得页面空荡荡。"""
        kbs = self.list_knowledge_bases()
        if kbs:
            return kbs[0]
        return self.create_kb(config.DEFAULT_KB_NAME, "首次启动自动创建")

    def delete_kb(self, kb_id: str) -> None:
        """
        删除整个知识库（文件夹一起删）。
        Windows 上如果向量库连接还开着，sqlite 文件会被占用导致删不干净，
        所以先关掉缓存的连接、清掉 chromadb 的进程内缓存，再重试几次删除。
        """
        store = self._stores.pop(kb_id, None)
        if store is not None:
            try:
                store._client.clear_system_cache()      # chromadb 内部按路径缓存了客户端
            except Exception:
                pass
            del store
            gc.collect()

        path = self._kb_dir(kb_id)
        for _ in range(4):
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                break
            time.sleep(0.3)

    # ---------------- 文件入库 ----------------
    def add_file(
        self,
        kb_id: str,
        filename: str,
        data: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict:
        """
        把一个文件写进知识库，返回结果字典：
          status: ok / duplicate / error
        整个流程：算指纹 → 查重 → 抽文字 → 切块 → 向量化入库 → 存原件 → 更新清单
        """
        manifest = self.get_kb(kb_id)
        if not manifest:
            return {"status": "error", "filename": filename, "chunks": 0, "message": "知识库不存在"}

        md5_hex = _md5_hex(data)
        # 1) 查重：同一份文件内容（MD5 相同）在同一个库里只入库一次
        for fid, info in manifest["files"].items():
            if info.get("md5") == md5_hex:
                return {
                    "status": "duplicate",
                    "filename": filename,
                    "file_id": fid,
                    "chunks": info.get("chunks", 0),
                    "message": f"《{filename}》已在本库中，跳过重复入库",
                }

        # 2) 抽文字
        try:
            docs = load_documents(filename, data)
        except Exception as e:
            return {"status": "error", "filename": filename, "chunks": 0, "message": str(e)}

        if not docs:
            if filename.lower().endswith(".pdf"):
                message = "没有解析到可用文字：这份 PDF 大概率是扫描件（整页是图片）"
                from core import ocr
                if not ocr.is_available():
                    message += "，且当前未启用云端 OCR（检查 .env 里的 OCR_ENABLED 和 Key）"
                else:
                    message += "，OCR 也没有识别出内容，可能是图片太模糊或只有图表"
            else:
                message = "没有解析到可用文字"
            return {"status": "error", "filename": filename, "chunks": 0, "message": message}

        # 统计有多少页是靠 OCR 读出来的，后面在提示里告诉用户
        ocr_page_count = sum(1 for doc in docs if doc.metadata.get("ocr"))

        # 3) 切块。chunk_size 是每块最大字数，chunk_overlap 是相邻块重叠字数
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size or config.DEFAULT_CHUNK_SIZE,
            chunk_overlap=chunk_overlap or config.DEFAULT_CHUNK_OVERLAP,
            separators=config.CHUNK_SEPARATORS,
            length_function=len,
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            return {"status": "error", "filename": filename, "chunks": 0, "message": "切块后没有内容"}

        # 4) 写入向量库。切片 id 用"文件指纹-序号"，重复写同一文件也只会覆盖不会翻倍
        file_id = md5_hex[:16]
        ids = [f"{file_id}-{i:04d}" for i in range(len(chunks))]
        uploaded_at = _now()
        for index, chunk in enumerate(chunks):
            chunk.metadata.update(
                {
                    "file_id": file_id,
                    "filename": filename,
                    "md5": md5_hex,
                    "chunk_index": index,
                    "page": int(chunk.metadata.get("page") or 0),
                    "uploaded_at": uploaded_at,
                }
            )

        try:
            store = self._store(kb_id)
            store.add_documents(documents=chunks, ids=ids)
        except Exception as e:
            return {"status": "error", "filename": filename, "chunks": 0, "message": f"向量化失败：{e}"}

        # 5) 原件存一份，文件名带上 file_id 前缀，避免重名覆盖；
        #    若原件落盘失败，回滚已写入的向量切片，避免留下界面不可见的孤立片段。
        stored_name = f"{file_id}_{_safe_name(filename)}"
        original_path = self._kb_dir(kb_id) / "files" / stored_name
        try:
            original_path.write_bytes(data)
        except Exception as e:
            try:
                store._collection.delete(where={"file_id": file_id})
            except Exception:
                pass
            return {"status": "error", "filename": filename, "chunks": 0, "message": f"原件保存失败，已回滚向量片段：{e}"}

        # 6) 更新清单；写清单失败时同样回滚向量与原件（尽力而为）
        manifest["files"][file_id] = {
            "filename": filename,
            "stored_name": stored_name,
            "md5": md5_hex,
            "size": len(data),
            "chunks": len(chunks),
            "pages": len(docs),
            "ocr_pages": ocr_page_count,
            "uploaded_at": uploaded_at,
        }
        manifest["updated_at"] = uploaded_at
        manifest["embedding_signature"] = manifest.get("embedding_signature") or embedding_signature()
        try:
            self._write_manifest(self._kb_dir(kb_id), manifest)
        except Exception as e:
            try:
                store._collection.delete(where={"file_id": file_id})
            except Exception:
                pass
            try:
                if original_path.exists():
                    original_path.unlink()
            except Exception:
                pass
            return {"status": "error", "filename": filename, "chunks": 0, "message": f"清单保存失败，已回滚向量与原件：{e}"}

        suffix = f"，其中 {ocr_page_count} 页为扫描页（已用 OCR 识别）" if ocr_page_count else ""
        return {
            "status": "ok",
            "filename": filename,
            "file_id": file_id,
            "chunks": len(chunks),
            "message": f"《{filename}》入库成功，共 {len(chunks)} 个知识片段{suffix}",
        }

    def remove_file(self, kb_id: str, file_id: str) -> dict:
        """删除一个文件：向量库里的切片、原件、清单记录三处一起清。"""
        manifest = self.get_kb(kb_id)
        if not manifest or file_id not in manifest["files"]:
            return {"status": "error", "message": "文件不存在"}

        info = manifest["files"][file_id]
        # 先删向量切片：失败时不要删原件和清单，否则失效向量会永久留在库里且界面看不到
        try:
            self._store(kb_id)._collection.delete(where={"file_id": file_id})
        except Exception as e:
            return {
                "status": "error",
                "message": f"删除《{info.get('filename')}》的向量片段失败，未改动原件与清单：{e}",
            }

        raw = self._kb_dir(kb_id) / "files" / info.get("stored_name", "")
        if raw.exists():
            raw.unlink()

        manifest["files"].pop(file_id, None)
        manifest["updated_at"] = _now()
        self._write_manifest(self._kb_dir(kb_id), manifest)
        return {"status": "ok", "message": f"已删除《{info.get('filename')}》及其 {info.get('chunks', 0)} 个片段"}

    def list_files(self, kb_id: str) -> list[dict]:
        manifest = self.get_kb(kb_id) or {"files": {}}
        files = [dict(info, file_id=fid) for fid, info in manifest["files"].items()]
        files.sort(key=lambda f: f.get("uploaded_at", ""), reverse=True)
        return files

    def file_path(self, kb_id: str, file_id: str) -> Path | None:
        """取某个文件的原件路径（找不到返回 None），用于"下载原件"。"""
        manifest = self.get_kb(kb_id)
        if not manifest or file_id not in manifest["files"]:
            return None
        path = self._kb_dir(kb_id) / "files" / manifest["files"][file_id].get("stored_name", "")
        return path if path.exists() else None

    def file_text(self, kb_id: str, file_id: str, max_chars: int = 12000) -> str:
        """
        取出一个文件在知识库里的正文（按页/块顺序拼好），用于"查看原件"预览。
        这里直接读向量库里已切好的片段，而不是重新解析原件——
        好处是快、不重复调用 OCR，而且看到的就是智能体实际检索到的内容。
        """
        try:
            raw = self._store(kb_id)._collection.get(
                where={"file_id": file_id}, include=["documents", "metadatas"]
            )
        except Exception:
            return ""

        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        # 两个列表长度理论上一致，但异常数据时 truncate 避免 zip 越界或错配
        rows = list(zip(documents[: len(metadatas)], metadatas))
        if not rows:
            return ""
        rows.sort(key=lambda pair: (pair[1].get("page") or 0, pair[1].get("chunk_index") or 0))
        text = "\n\n".join(doc for doc, _ in rows if doc)
        return text[:max_chars]

    # ---------------- 检索 ----------------
    def search(
        self,
        kb_ids: list[str],
        query: str,
        k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[dict]:
        """
        在若干知识库里检索，返回按相关度从高到低排好的片段列表。
        score 是相关度（0~1，越大越像），低于阈值的直接丢掉，
        这样"问的问题库里根本没有"时不会硬塞几条无关资料给模型。
        """
        k = k or config.TOP_K
        threshold = config.SCORE_THRESHOLD if score_threshold is None else score_threshold

        collected: dict[str, dict] = {}     # 用内容做 key 去重（不同库可能有同一文件）
        for kb_id in kb_ids:
            try:
                store = self._store(kb_id)
                pairs = store.similarity_search_with_relevance_scores(query, k=k)
            except Exception:
                continue

            for doc, score in pairs:
                meta = doc.metadata or {}
                # 跨库去重键：优先用稳定的来源标识（文件指纹 + 切片序号），
                # 退化为整段内容哈希；不能用前 80 字前缀（开头相同的不同片段会误合并）。
                file_id = meta.get("file_id")
                if file_id is not None and meta.get("chunk_index") is not None:
                    key = f"id:{file_id}:{meta.get('chunk_index')}"
                elif meta.get("md5") and meta.get("chunk_index") is not None:
                    key = f"md5:{meta.get('md5')}:{meta.get('chunk_index')}"
                else:
                    key = "content:" + _md5_hex(doc.page_content.encode("utf-8"))
                item = {
                    "content": doc.page_content,
                    "metadata": meta,
                    "score": float(score) if score is not None else 0.0,
                    "kb_id": kb_id,
                }
                if key not in collected or item["score"] > collected[key]["score"]:
                    collected[key] = item

        results = [r for r in collected.values() if r["score"] >= threshold]
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:k]

    # ---------------- 统计 ----------------
    def stats(self, kb_id: str) -> dict:
        manifest = self.get_kb(kb_id) or {"files": {}}
        chunks_in_manifest = sum(f.get("chunks", 0) for f in manifest["files"].values())
        try:
            chunks_in_db = self._store(kb_id)._collection.count()
        except Exception:
            chunks_in_db = chunks_in_manifest
        size_bytes = sum(f.get("size", 0) for f in manifest["files"].values())
        return {
            "file_count": len(manifest["files"]),
            "chunk_count": chunks_in_db or chunks_in_manifest,
            "size_mb": round(size_bytes / 1024 / 1024, 2),
            "embedding_signature": manifest.get("embedding_signature", ""),
        }

    def embedding_mismatch(self, kb_id: str) -> bool:
        """库是用旧嵌入模型建的（换过模型）时返回 True，检索结果会不准。"""
        manifest = self.get_kb(kb_id) or {}
        stored = manifest.get("embedding_signature", "")
        return bool(stored) and stored != embedding_signature()

    def raw_file_path(self, kb_id: str, file_id: str) -> Path | None:
        manifest = self.get_kb(kb_id) or {"files": {}}
        info = manifest["files"].get(file_id)
        if not info:
            return None
        path = self._kb_dir(kb_id) / "files" / info.get("stored_name", "")
        return path if path.exists() else None

    # ---------------- 内部工具 ----------------
    def _kb_dir(self, kb_id: str) -> Path:
        return self.root / kb_id

    def _read_manifest(self, kb_dir: Path) -> dict | None:
        path = kb_dir / "manifest.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_manifest(self, kb_dir: Path, manifest: dict) -> None:
        path = kb_dir / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def _store(self, kb_id: str) -> Chroma:
        """打开（或复用）某个知识库的向量库连接。"""
        if kb_id in self._stores:
            return self._stores[kb_id]

        store = Chroma(
            collection_name=kb_id,
            embedding_function=get_embedding_model(),
            persist_directory=str(self._kb_dir(kb_id) / "chroma"),
            collection_metadata={"hnsw:space": "cosine"},   # 用余弦距离，相关度更直观
        )
        self._stores[kb_id] = store
        return store


_manager: KnowledgeBaseManager | None = None


def get_kb_manager() -> KnowledgeBaseManager:
    """全局只用一个管理器实例（避免每次交互都新建连接）。"""
    global _manager
    if _manager is None:
        _manager = KnowledgeBaseManager()
    return _manager


if __name__ == "__main__":
    # 自测：建库 → 入库一段文本 → 检索 → 统计
    kb = get_kb_manager()
    demo = kb.create_kb("自测库")
    res = kb.add_file(demo["id"], "测试.txt", "这是第一条测试资料：项目代号 rag_demo1。".encode("utf-8"))
    print(res)
    print(kb.search([demo["id"]], "项目代号是什么"))
    print(kb.stats(demo["id"]))
