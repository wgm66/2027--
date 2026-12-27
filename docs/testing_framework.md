# 测试框架说明

> 状态：已落地离线测试框架（pytest + Hypothesis + pytest-cov + CI 工作流）。当前 106+ 项离线测试通过；Rattle 等价测试为可选。

## 1. 设计目标

- **离线可重复**：不联网、不需要 `DASHSCOPE_API_KEY`；第三方依赖缺失时由 `tests/conftest.py` 提供最小桩（真实包存在时优先用真实包）。
- **隔离**：所有路径经 `tmp_config` 夹具重定向到 pytest 临时目录，不写工作区 `data/`、`chat_history/`。
- **分层**：
  - `tests/test_utils.py`：`core/utils.py` 纯函数（PDF 导出意图、清屏指令、导出目标选择、公式归一化/LaTeX→纯文本，含 Hypothesis 属性测试）。
  - `tests/test_memory.py`：会话持久化、压缩阈值、归档（gzip 读取/按天清理）、摘要失败回退、历史预算。
  - `tests/test_model_factory.py`：`BatchedEmbeddings` 分批与重试、配置签名、provider 错误分支。
  - `tests/test_kb_store.py`：`KnowledgeBaseManager` 建库/入库/MD5 去重/删除（FakeStore）/预览/搜索阈值/`_safe_name`/`_md5_hex`。
  - `tests/test_loaders.py`：TXT/MD 编码探测、PDF 页号与空页跳过（FakeReader）。
  - `tests/test_rag_service.py`：`build_context` 预算/截断/来源定位；无命中不调用模型；有命中组装 answer+sources。
  - `tests/test_rattle_kernel.py`：可选 Rattle 内核等价测试（见 `docs/rattle_adoption.md`）。
- **CI**：`.github/workflows/ci.yml`——Ubuntu + Windows × Python 3.10/3.12 跑 `pytest -m "not e2e"` 与覆盖率；ruff 告警不阻塞；Rattle 步骤占位。
- **标记**：`unit`（现有测试均为离线单元测试）；`e2e` 留给需真实密钥的网络测试（未实现，默认不跑）。

## 2. 运行方式

```bash
pip install -r requirements-dev.txt
python -m pytest -q                   # 全部离线测试（默认）
python -m pytest -q --cov=core --cov-report=term-missing
RATTLE_BIN=<kernel.exe> python -m pytest -q tests/test_rattle_kernel.py   # 可选
```

本机（无系统 Python/真实依赖）使用临时便携 Python 3.12.7 运行：`106 passed`；设置 `RATTLE_BIN` 后 Rattle 等价测试 `1 passed`。

## 3. 现状边界（如实记录）

- 本机未安装真实 LangChain/Chroma/Streamlit 等依赖，测试在 `tests/conftest.py` 的极简桩上运行（`PromptTemplate/班模型/Chroma/TextSplitter/PdfReader` 等）；已在 CI 配置真实依赖安装，但真实环境下测试的通过情况尚未在本地验证。
- 工作区 `core/` 是**未合入 PR #1 的基线版本**；测试按基线行为断言（如摘要上限 `*2`、归档同秒覆盖、删除异常被吞、重试无显式 sleep 等），因此与 PR #1 的修复并不对应。合并 PR #1 后应同步更新相应断言。
- 未覆盖：真实 LLM/Embedding/OCR 调用、`app.py` UI（Streamlit AppTest/Playwright）、`report_pdf.py` 的 PDF 渲染字节校验、`core/agent.py` 流式事件（需更完整的 langchain 桩）、`core/ocr.py`。
- 覆盖率数字未在本地生成（缺 `pytest-cov` 运行时完整依赖）；CI 会输出。

## 4. 参考实践

- pytest 官方文档：https://docs.pytest.org/en/stable/
- Hypothesis：https://hypothesis.readthedocs.io/
- LangChain 测试指南：https://python.langchain.com/docs/contributing/testing/
- GitHub Actions Python CI：https://github.com/actions/setup-python
- Rattle 官方发布与风险声明：https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.3
