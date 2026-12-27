# Rattle 试点与采纳说明（Phase 0）

> 适用版本：Rattle 0.1.0-preview.3（x86_64-windows 包，commit `5e4eded2ac5599c3f13a62d70219694c4853e85e`，SHA-256 已校验）
> 状态：**纯探索性试点，未接入生产路径任何一处**；Python 实现仍是唯一生效版本。

## 1. 结论摘要

| 能力 | Windows（本机实测） | Linux（官方说明） |
|---|---|---|
| `cargo rattle check`（类型/语法） | ✅ 通过 | ✅ |
| `cargo rattle build` / `run`（无证明） | ✅ 通过 | ✅ |
| `cargo rattle prove`（契约形式化证明） | ❌ 拒绝执行：`prove is for Linux only: nothing models Windows` | 支持 |
| 导出可被其他语言直接链接的共享库（`--shared`） | ❌ `--shared needs an image, and cargo rattle makes none for Windows yet` | 支持 |
| 从 Rattle 程序启动外部进程（`std::process::Command`） | ✅ 已验证可启动 Python 并等待退出 | 支持 |

因此：**在当前 Windows 环境，“用 Rattle 重写可靠性关键部分”只能做到语法/类型检查 + 无证明编译运行 + 等价测试**，拿不到任何形式化保证。要拿到证明，需要 Linux x86-64（AVX2）环境跑 `cargo rattle prove`（GitHub Actions ubuntu-latest 是可行路径）。

## 2. 试点内容（`rattle/reliability_kernel/`）

纯函数内核，对应当前 Python 侧的可重试/预算策略（`core/model_factory.py::BatchedEmbeddings` 的退避与 `core/rag_service.py::build_context` 的预算裁剪）：

- `src/lib.rt`：`clamp_backoff(next, limit)`（`ensures result <= limit`）、`remaining_budget(budget, cost)`（`ensures result <= budget`），均为 `#[total]`。
- `src/main.rt`：可执行程序，输出 backoff/remaining 样例，并在带参数时通过 `std::process::Command` 启动该参数（用于演示与 Python 互通）；并附带 Rattle 自测： `backoff=8 remaining=60`。
- `Rattle.json` / `proofs/Lib.antt`：`cargo-rattle new --lib` 模板与默认 tactic 行。

实测记录（Windows 10/11 x64）：

```
$ cargo-rattle check   # exit 0，提示 "nothing was proved: ... on Linux only"
$ cargo-rattle build   # exit 0，5 functions: 0 proved, 2 with contract unproved, 3 no contract
$ cargo-rattle run     # exit 0，输出 backoff=8 remaining=60
$ cargo-rattle prove   # exit 1：`prove` is for Linux only: nothing models Windows
$ cargo-rattle build --lib --shared  # exit 101：--shared needs an image, and `cargo rattle` makes none for Windows yet
$ cargo-rattle status  # 显示 "not proved here: proofs need Linux"
```

Windows 上 `cargo-rattle` 需要 Python 3.11+（本机使用临时便携 Python 3.12.7 在 PATH 上运行）。

## 3. 等价测试（`tests/test_rattle_kernel.py`）

- 默认跳过（需设置 `RATTLE_BIN=<编译后的 reliability_kernel_main.exe>` 才运行）。
- 当 `RATTLE_BIN` 可用：传入当前 Python 解释器作为参数，验证程序输出 `backoff a lim -> v` 与 `remaining b c -> v` 与 Python 参考实现 `py_backoff/py_remaining` 一致，并验证 `spawned Ok(ExitStatus(ExitStatus(0)))`。
- 实测：`RATTLE_BIN=...reliability_kernel_main.exe` 时 `1 passed`。

## 4. 未完成 / 不能声称的部分

1. **未获得任何形式化证明**：`prove` 在 Windows 上被硬拦截；本环境没有 Linux 运行时。`ensures result <= limit` / `remaining` 等契约目前只经过类型检查，**未经证明检查器验证**。
2. **未接入生产代码**：`core/` 或 `app.py` 均无 `rattle` 引用；没有开关（按“默认不启用”门控，尚未做任何替换）。
3. **未建立 Python↔Rattle 的稳定 ABI**：Windows 不支持 `--shared`；目前仅有“启动子进程”这一种互通演示，开销高，不适合热路径。
4. **Linux 证明待 CI 验证**：本机无 Linux；`.github/workflows/ci.yml` 中 Rattle 步骤只做占位告警，尚未接入 `rattle-foundation/rattle` 的下载/安装脚本与 `prove` 门禁。若需要在 Linux CI 上证明，下一步是在 ubuntu-latest 安装预览包并对 `rattle/reliability_kernel` 运行 `cargo-rattle prove`，处理 AnTT 开放目标（大概率需要 `specs/`、`proofs/Invariants.antt`）。

## 5. 后续建议（Phase 2+，需你确认后执行）

- **在 ubuntu-latest CI 中运行 `cargo-rattle prove`**：先把 `clamp_backoff`/`remaining_budget` 证明下来（纯函数、无循环，最有希望一次通过；失败时按 `cargo rattle guide` 处理开放目标，绝不削弱契约或加 `unproved`）。
- 若证明通过：可考虑把“退避上限/预算裁剪”的纯策略函数定为权威实现，Python 通过子进程/文件/FFI 调用；**由于 Windows `--shared` 不可用，生产接入暂不建议**，维持 Python 实现 + Rattle 契约作为可验证规范即可。
- 其他候选：`core/utils.py` 的导出意图判定矩阵（字符串/正则语义在 Rattle 中表达成本高，ROI 低），暂不建议。
- 风险：Rattle 0.1.0-preview.3 官方声明“early preview, nobody has audited it… don’t rely on it for anything that matters yet”；采纳前需跟踪后续版本与威胁模型。

## 6. 参考链接

- 仓库：https://github.com/rattle-foundation/rattle
- 预览版发布说明：https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.3
- 语言参考：https://github.com/rattle-foundation/rattle/blob/v0.1.0-preview.2/rattle/docs/language/README.md
- 威胁模型：https://github.com/rattle-foundation/rattle/blob/v0.1.0-preview.3/rattle/docs/THREAT_MODEL.md
- 打包后的 `README.md`（本地解压包内）明确：Windows 仅构建/运行，不证明；`--shared` 未实现；`cargo-rattle test` 仅 Bazel 模块内可用。
