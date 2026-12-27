# SG-agent 项目总体结构报告

> 项目代号：`rag_demo1` · 报告日期：2026-12-27 · 对应代码快照：工作区当前版本
> 技术栈：Streamlit + LangChain 1.x（`create_agent`） + Chroma + DashScope（默认 `qwen-max` / `text-embedding-v4`），可选 OpenAI 兼容接口或本地 Ollama。

## 1. 定位

一个**本地优先、单用户**的私有知识库问答系统：上传 PDF / DOCX / TXT / Markdown 到多个独立知识库，聊天时只依据检索到的片段作答并附出处，可按指令导出 PDF 或生成结构化分析报告；会话过长时自动压缩摘要并归档原文，但**不压缩向量库**。

## 2. 分层架构

```
┌─────────────────────── UI 层 app.py（Streamlit）──────────────────────┐
│ 侧边栏：知识库切换/新建/删除 · 上传入库 · 文件清单（查看/下载原件/删除）│
│        会话与记忆（跨库检索、立即压缩、清空聊天窗、导出对话 PDF）        │
│ 主区域：标题徽标 · 对话流 · 出处弹窗 · 按需出现的 PDF 按钮 · 圆角输入框   │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ 事件：chat_input(文字+附件) / 侧边栏操作
┌──────────────────────────────▼─────────────────────────────────────────┐
│ Agent 层 core/agent.py（LangChain create_agent + ReAct 工具调用）       │
│  search_knowledge_base · search_all_knowledge_bases · list_knowledge_files│
│  generate_report_pdf · get_current_datetime                             │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ 工具调用 / 直接调用
┌──────────────────────────────▼─────────────────────────────────────────┐
│ 能力层 core/rag_service.py · core/memory.py · core/report_pdf.py         │
│  core/model_factory.py · core/loaders.py · core/ocr.py · core/utils.py   │
│  RagService（检索+上下文预算+严格按资料总结/写报告）                     │
│  ChatMemory（历史预算→LLM 摘要→gzip 归档→磁盘清理）                     │
│  report_pdf（Markdown→A4 PDF，中文 STSong-Light）                       │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ 向量读写 / 文件读写 / 云端 API
┌──────────────────────────────▼─────────────────────────────────────────┐
│ 存储与外部服务                                                            │
│  data/knowledge_bases/<kb_id>/{chroma,files,manifest.json} · data/reports │
│  chat_history/*.json · chat_history/archive/*.jsonl.gz · logs/           │
│  DashScope / OpenAI 兼容端点 / Ollama / qwen-vl-ocr（扫描页）             │
└─────────────────────────────────────────────────────────────────────────┘
```

## 3. 目录与模块职责

| 路径 | 职责 | 关键符号 |
|---|---|---|
| [app.py](../app.py) | 唯一入口；`st.session_state` 驱动状态；渲染侧边栏/对话/出处/下载；快捷指令预判 | `main`, `render_sidebar`, `render_history`, `stream_answer`, `try_text_command`, `derive_title` |
| [config.py](../config.py) | 全局配置中心：路径、模型、分块、阈值、记忆参数、PDF 字体；import 时自动建目录 | `BASE_DIR`, `KB_ROOT`, `TOP_K`, `read_prompt` |
| [core/agent.py](../core/agent.py) | 注册 5 个工具，流式事件 `delta/reset/tool/done`，模块级 `_CTX` 传递每轮范围与产物 | `KnowledgeAgent`, `TOOLS`, `_CTX` |
| [core/rag_service.py](../core/rag_service.py) | 检索→`build_context` 预算裁剪→总结/写报告；无命中直接拒答不调用模型 | `RagService.answer`, `write_report` |
| [core/kb_store.py](../core/kb_store.py) | 知识库 CRUD、MD5 查重、切片入库（id=`file_id-序号`）、删除、预览、跨库检索/统计 | `KnowledgeBaseManager` |
| [core/loaders.py](../core/loaders.py) | PDF 逐页解析（含扫描页 OCR）、DOCX 段落+表格顺序、TXT/MD 编码探测 | `load_documents`, `_load_pdf` |
| [core/ocr.py](../core/ocr.py) | `pypdfium2` 渲染页面 → `qwen-vl-ocr`；仅当文本 &lt; 20 字且 OCR 可用才触发，单文件上限 200 页 | `is_available`, `ocr_pdf_pages` |
| [core/memory.py](../core/memory.py) | JSON 会话；消息 &gt;16 或字数 &gt;4000 触发摘要（保留最近 6 条）；归档 gzip，按天数/总大小清理 | `ChatMemory` |
| [core/model_factory.py](../core/model_factory.py) | 工厂 + LRU 缓存；`BatchedEmbeddings` 按 10 条分批并重试；嵌入指纹位数用于库告警 | `get_chat_model`, `get_embedding_model`, `embedding_signature` |
| [core/report_pdf.py](../core/report_pdf.py) | reportlab 手写 Markdown→PDF（标题/列表/引用/代码/表格），`CJK` 换行，页码页脚 | `markdown_to_pdf`, `markdown_to_pdf_bytes` |
| [core/utils.py](../core/utils.py) | PDF 导出意图正则、清屏指令、公式归一化（网页 KaTeX / PDF Unicode） | `is_export_command`, `pick_export_target`, `normalize_math_markdown`, `latex_to_plain` |
| [prompts/](../prompts) | 4 份提示词：系统、检索总结、记忆压缩、报告；强制仅依据资料并标注来源 | `read_prompt` 读取 |
| [.streamlit/config.toml](../.streamlit/config.toml) | 主题与 `maxUploadSize=300`；需与 `config.MAX_UPLOAD_MB` 一致 | — |
| [requirements.txt](../requirements.txt) | Python 依赖（Streamlit ≥1.43、LangChain 1.x、Chroma、DashScope、reportlab 等） | — |

## 4. 关键数据流

### 4.1 文件入库
1. 界面读字节 → `kb_store.add_file`；先算 MD5 与当前库清单比对，重复直接跳过。
2. 按扩展名解析：PDF（pypdf 逐页，带页码）、DOCX（XML 子节点原始顺序：段落与表格交替）、TXT/MD（UTF-8→GBK/GB18030）。
3. PDF 页文字 &lt; `OCR_MIN_TEXT_CHARS`（20）判定为扫描页：`ocr.is_available()` 时按 200 DPI 渲染 → `qwen-vl-ocr` → 回填文本并标记 `ocr=true`。
4. `RecursiveCharacterTextSplitter`（默认 800 / 重叠 120，中文分隔符）。
5. 元数据 `file_id/filename/md5/chunk_index/page/uploaded_at` 写入 Chroma（余弦空间，`hnsw:space=cosine`）；`file_id = md5[:16]`，切片 id `file_id-0000`。
6. 原件存 `files/<file_id>_<safe_name>`，更新 `manifest.json`（大小/片段数/页数/OCR 页数/时间）。

### 4.2 问答
`app` 取 `memory.history_for_model()` → `agent.stream_events(question, history, kb_ids)` → 模型决定是否调工具 → `RagService.answer` 检索 Top-K（默认 6，阈值 0.15）→ `build_context` 裁剪（单条 1200，总 6000）→ 严格按资料总结并带 `【资料N】` 标记 → 工具返回答案+出处给模型 → 模型流式整合 → 界面显示并保存到 `memory`；超过阈值触发 `memory.compress()`。

### 4.3 报告生成
“写一份 XX 报告” → `generate_report_pdf(topic)`：检索（K≥8）→ `report_prompt`（固定六节结构）→ `markdown_to_pdf` 落盘 `data/reports` → 返回路径给界面显示下载按钮；无命中不生成并说明缺口。

### 4.4 记忆压缩（只压对话，不动向量库）
- **第一层**：`history_for_model` 按 2400 字预算取最近消息（`MEMORY_PROMPT_CHAR_BUDGET`）。
- **第二层**：消息 &gt;16 条或累计 &gt;4000 字 → 保留最近 6 条，较早对话 + 旧摘要 → 压缩提示词（≤300 字）；若摘要仍超 600 字（当前实现按 `SUMMARY_MAX_CHARS` 口径已统一为 300，见 PR #1）再压一次。
- **第三层**：被压缩原文写入 `chat_history/archive/<session>_<ts>.jsonl.gz`；归档超 20 MB 或 30 天清理最旧。
- 会话持久化：`chat_history/local_user.json`（`summary/messages/compress_count/...`），支持 `clear_display_keep_memory`。

### 4.5 界面快捷指令（不经模型）
- 清屏：`清空聊天窗/清屏/clc/cls/clear` 等 → `clear_display_keep_memory()`。
- 导出：`导出pdf/PDF` 或用户对上一条征询回“要/好/导出” → `pick_export_target` 跳过反问/过短回答 → 直接生成 PDF；带新内容（如“输出贪吃蛇代码 pdf”）按正常提问处理。

## 5. 可靠性相关现状与缺口

**已具备**：MD5 入库幂等；切片 id 幂等；原件/清单/向量按库隔离；检索阈值过滤与拒答；上下文与历史预算；摘要归档；导出意图误判防护；嵌入分批（每批 10 条）重试（最多 3 次，无退避）。

**已知缺口（本次 PR #1 已修部分标 ✅，其余待后续）**：
- ✅ 删除向量失败被 `pass` 吞掉（现已返回 error 且不动原件/清单）。
- ✅ `file_text` docs/metadata 长度不一致容错。
- ✅ 摘要上限口径不统一与失败回退丢旧摘要。
- ✅ 归档同秒覆盖。
- ✅ Agent `last_sources/last_reports` 跨轮残留（每轮清空）。
- ✅ 嵌入重试退避（指数，上限 8s）。
- ⏳ `core/agent.py::_CTX` 模块级全局状态：单机单用户可用，多人/多会话并发会串数据。
- ⏳ `core/rag_service.py::build_context` 遇单段超预算直接 `break`，会丢弃后续更短片段（可改 `continue`/截断）。
- ⏳ `core/kb_store.py::search` 跨库去重键取 `content[:80]`，开头相同的不同片段会误合并。
- ⏳ 外部调用无显式超时配置（依赖 SDK 默认）；重试仅覆盖嵌入文档批量，LLM/OCR 无统一重试层；重试无退避（固定循环）。
- ⏳ 入库过程非事务：向量写入后若存原件/写清单失败会留下不一致（当前无回滚）。
- ⏳ `app.py` 懒加载 LLM/Agent 失败仅提示重启；无单进程并发锁。
- ⏳ **基线待修**：`core/loaders.py::_decode_text` 先试 `utf-8` 再试 `utf-8-sig`，带 BOM 文件会保留 `\ufeff` 前缀（本次测试按现状断言，未改代码）。
- ✅ 测试基础设施：本次已建立 `tests/`（pytest + Hypothesis + 离线伪依赖桩）与 CI，见 `docs/testing_framework.md`。

## 6. 文档一致性校正（本次核实）

- [设计报告.md](../设计报告.md)：被动导出已改为“提问明确要 PDF / 对征询短确认时出现按钮”；OpenAI 模型名改为 `CHAT_MODEL_NAME`；侧边栏顶部现在显示产品名与图标（不显示模型名）。
- [使用说明.md](../使用说明.md)：删除仅适用于原机器的 `D:\2027大挑\.venv` / PyCharm 预置配置路径，改为通用说明。
- 其余设计报告与代码总体符合（如工具清单、分层、压缩规则、快捷指令、公式处理）。

## 7. 数据目录与部署要点

```
data/knowledge_bases/<kb_id>/{chroma/, files/, manifest.json}   # 每库物理隔离
data/reports/*.pdf · chat_history/local_user.json · chat_history/archive/*.gz · logs/
```
- 备份：复制 `data/` 与 `chat_history/`；迁移：复制项目目录（含 `prompts/`、`assets/`），重装依赖并配置 `.env`。
- 密钥仅在 `.env`（`.gitignore` 排除）；嵌入模型更换需重建知识库（`embedding_mismatch` 告警）。
- 单用户本地运行；扫描版 PDF 的 OCR 内容会发送到 DashScope（可在 `.env` `OCR_ENABLED=0` 关闭）。
