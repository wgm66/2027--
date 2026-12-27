# SG-agent 知识库问答项目（仓库根目录说明）

本仓库包含两类内容：

- `rag_demo1/`：**应用源码**（Streamlit + LangChain 1.x + Chroma + DashScope/OpenAI 兼容/Ollama），入口为 `rag_demo1/app.py`；应用自身的说明见 [rag_demo1/使用说明.md](rag_demo1/使用说明.md) 与 [rag_demo1/设计报告.md](rag_demo1/设计报告.md)。
- 仓库根目录：工程化配套——`tests/`（离线测试）、`docs/`（结构/测试/Rattle 报告）、`rattle/`（Rattle 试点内核）、`pyproject.toml`、`requirements-dev.txt`、`.github/workflows/ci.yml`。

## 快速开始

```bash
# 运行应用（需要 Python 3.10+ 与 .env 中的 DASHSCOPE_API_KEY）
pip install -r rag_demo1/requirements.txt
cd rag_demo1 && python -m streamlit run app.py

# 运行测试（离线，不需要任何 API Key）
pip install -r requirements-dev.txt
python -m pytest -q
python -m pytest -q --cov=rag_demo1/core --cov-report=term-missing

# 可选：Rattle 内核等价测试（先编译 reliability_kernel，见下文）
RATTLE_BIN=<kernel 可执行文件路径> python -m pytest -q tests/test_rattle_kernel.py
```

## 文档索引

| 文档 | 用途 |
|---|---|
| [docs/project_structure_report.md](docs/project_structure_report.md) | 项目总体结构、数据流、可靠性缺口与修复进展 |
| [docs/testing_framework.md](docs/testing_framework.md) | 测试框架、分层策略、运行方式与覆盖率结果 |
| [docs/rattle_adoption.md](docs/rattle_adoption.md) | Rattle 语言调研结论、Windows/Linux 能力差异与试点范围 |
| [rag_demo1/使用说明.md](rag_demo1/使用说明.md) | 应用安装、日常使用与常见问题 |
| [rag_demo1/设计报告.md](rag_demo1/设计报告.md) | 应用设计取舍与架构说明 |

## Rattle 试点目录（`rattle/reliability_kernel/`）

- `src/lib.rt`：带契约的纯函数内核（`clamp_backoff`、`remaining_budget`）。
- `src/main.rt`：可执行样例（输出 backoff/remaining 示例，并可启动外部进程）。
- `proofs/Lib.antt`：默认证明 tactic。
- 状态：**未接入生产代码**；Windows 上 `cargo-rattle prove` 被官方禁用（无 Windows 模型），形式化证明需在 Linux CI（`.github/workflows/ci.yml` 的 `rattle` 作业）执行。细节见 `docs/rattle_adoption.md`。

## CI

`.github/workflows/ci.yml`：
- `test`：Ubuntu + Windows × Python 3.10/3.12，安装 `requirements-dev.txt` 后跑离线 pytest 与覆盖率。
- `rattle`：Ubuntu 上安装 Rattle 0.1.0-preview.3，运行 `cargo-rattle check/prove/build` 并执行等价测试。
