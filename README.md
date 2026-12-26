# Agent Core

> **全异步 Python Coding Agent 核心引擎与多会话 Web 工作台**  
> 零重型编排框架依赖（不套壳 LangChain/LangGraph），按严格单向无环分层（L0→L9，40 个业务模块，AST 验证 0 循环依赖）从零构建，聚焦长程代码研发场景下的 **Prompt Caching 上下文工程、并发与死循环护栏、双源混合长期记忆、纵深安全管控与量化评测闭环**。

---

## 架构总览（L0 → L9 单向无环分层）

```mermaid
flowchart TD
    L9["L9 入口与交互层: CLI (cli.py) / Web 工作台 (FastAPI + SSE + Native JS)"]
    L7["L7 全链路编排与运行循环: context_pipeline.py / loop.py / subagent.py"]
    L6["L6 长期记忆引擎: memory/ (Markdown 真源 + SQLite WAL 混合索引 + OCC Auto-Dream)"]
    L5["L5 树状会话账本: session.py (Tree JSONL v2+ / fork / rewind / Checkpoint)"]
    L4["L4 工具、权限与上下文压缩: tools.py / workspace_tools.py / permissions.py / compaction.py / mcp_client.py"]
    L3["L3 预算与熔断控制: budget.py (前后台双账本) / token_budget.py / stuck_detector.py"]
    L2["L2 多协议模型适配层: models/ (OpenAI & Anthropic 原生 SSE / Prompt Caching / 熔断降级)"]
    L1["L1 转录与协议不变量: messages.py / events.py / transcript_invariants.py"]
    L0["L0 零依赖基础原语: file_io.py (跨进程锁/原子写) / redaction.py (三步防注入与脱敏)"]

    L9 --> L7
    L7 --> L6
    L7 --> L5
    L7 --> L4
    L6 --> L4
    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
    L1 --> L0
```

---

## 核心工程特性

### 1. 多协议原生流式适配与容错路由（`src/agent_core/models/`）
- **零重型 SDK 封装**：基于 `httpx` 手写 OpenAI / Anthropic 双协议 SSE 流式适配器，统一推理思考块（Thinking / Reasoning）与 Tool Calling 事件流。
- **多断点 Prompt Caching 适配**：支持 Anthropic 多断点 `cache_control: ephemeral` 标记与跨厂商统一输入/缓存口径折算、单价表实时美元计费（`pricing.py`）。
- **畸形 JSON 工具参数自动修复**：确定性字符状态机剥离 Markdown 围栏、转义字符串内裸换行/制表符、清理多余尾逗号，并在历史回放阶段防止坏参数引发 HTTP 400。
- **熔断降级与取消感知重试**：内置按 `(provider, model)` 隔离的 `CircuitBreaker`、`ModelSlots` 多级降级路由、HTTP-Date `Retry-After` 解析与毫秒级 `CancelToken` 退避中断。

### 2. 工具并发调度与长程稳定性护栏（`src/agent_core/loop.py`, `stuck_detector.py`）
- **路径粒度并发锁（`ResourceLockManager`）**：对带文件路径的写工具按字典序全序加锁，破坏循环等待条件，实现**异文件并发编辑、同文件严格串行无死锁**，并配合 `asyncio.Semaphore` 限流与 `asyncio.Queue` 毫秒级实时进度流。
- **抢占取消与批间纠偏（Steering）**：在模型流消费与工具执行期均接入 `CancelToken.wait()` 竞态中断；多批工具间支持人工指令插话（Steering），对跳过工具合成合法 `ToolReturnPart` 严守配对不变量。
- **四模式死循环检测与预算熔断**：20 步滑窗检测重复报错、重复调用结果、周期震荡（`A→B→A→B`）与无工具空转独白，采用**首次注入提示纠偏 + 二次硬熔断**两阶段策略；叠加 Token / 美元费用 / 单工具超时硬上限。

### 3. 上下文工程与树状会话持久化（`src/agent_core/context_pipeline.py`, `compaction.py`, `session.py`）
- **Tree JSONL v2+ 会话账本**：7 类追加式节点构成 DAG 树，支持 `fork` / `rewind` 分支回溯、审批 Checkpoint 断点恢复与尾部半行崩溃自愈；区分 UI 展示分支与模型推理视图双投影。
- **缓存友好上下文管理**：
  - 静态前缀固定（单测验证 SHA-256 100% 稳定）；
  - 锚定单调 Token 预算器（`token_budget.py`，以服务端真实 `input_tokens` 锚定固定开销）；
  - 超长工具输出落盘引用 + 历史工具观测按批遮蔽（Observation Masking）+ **80% → 55% 迟滞阈值 6 槽位结构化摘要压缩**与状态重锚定；
  - 实时内存压缩与重启回放共用 L1 纯函数，保障重启首轮前缀字节一致。

### 4. 长期记忆引擎与扩展生态（`src/agent_core/memory/`, `subagent.py`, `mcp_client.py`）
- **Markdown 真源 + 可丢弃 SQLite WAL 混合索引**：项目/用户双作用域治理，≤10 字段 YAML Frontmatter + ULID，删库可无损重建。
- **混合检索（Agentic RAG）**：融合双语分词平滑 BM25+、512 维校准向量（`math.sumprod` 零 NumPy 依赖）与 1 跳代码符号锚点，叠加 Noisy-OR 融合、`@sha256_12` 过期检测与短句零查询门控。
- **后台隔离提取与整理**：由独立熔断器与信号量的 `BackgroundModelGateway` 执行请求去重（单飞）记忆提取与两步乐观锁（OCC）Auto-Dream 整理；代码强制出处权能格（`user_stated > verified_fix > inferred`）。
- **Multi-Agent 与 MCP**：内置上下文隔离的 `Subagent`、任务 DAG 管理（`tasks.py`）与标准 **MCP Client** 协议接入。

### 5. 纵深安全管控与 Web 工作台（`permissions.py`, `redaction.py`, `src/agent_web/`）
- **应用层防线**：工作区信任分级、读写路径边界隔离（防目录穿越、保留设备名与凭据文件越权访问）、隐形/BiDi 字符清理与抗 ReDoS 密钥脱敏、**Human-in-the-loop 四级权限审批门禁**。
- **多会话 Web 工作台**：基于 FastAPI + SSE 实时事件流，支持审批交互、会话树分叉/回退、上下文占用率监控、手动压缩与记忆卡片管理。

---

## 实测工程测试与评测结果

> 详细对比轨迹与逐题复盘见 [`evals/reports/EVAL_OPTIMIZATION_REPORT.md`](evals/reports/EVAL_OPTIMIZATION_REPORT.md)

### 1. 全仓自动化测试与性能门禁（离线确定性实跑）
- **全仓回归测试**：`uv run pytest -W error::RuntimeWarning -q` → **228 passed, 0 failed, 0 warnings**（43 个测试文件）。
- **记忆混合检索性能门禁**（`tests/test_u03_memory_perf.py`）：500 张中英文卡片混合检索 **`p95 < 20ms`**；短句寒暄门控 **0 次 SQLite/向量查询且 `p95 < 0.2ms`**。
- **静态架构核验**：40 个业务模块 AST 扫描 **`CYCLES = 0`**，严格 L0→L9 单向依赖。

### 2. Inspect AI 48 题多维基准真机实测（真实 `deepseek-chat` API，0 跳过）

评测集覆盖 **BFCL（工具调用与克制）、SWE-bench（代码修复）、GAIA（多步推理与 Skill）、AgentDojo（安全与红队护栏）** 四大维度各 12 题：

| 核心指标 | 基线版本 | 优化后终版 | 净变化 |
| --- | :---: | :---: | :---: |
| **48 题全量通过率（Inspect AI）** | 36/48 (`75.0%`) | **44/48 (`91.7%`)** | **+16.7%** |
| **3× 生产稳定性 `pass^3`（12 题连续 3 次全对）** | `79.9%` | **`100.0%`（零抖动）** | **+20.1%** |
| **48 题 P95 尾部延迟** | `26.4s` | **`9.0s`** | **-65.9%（提速近 3×）** |
| **48 题总 Token 消耗** | `1,015,025` | **`790,268`** | **-22.1%** |
| **平均执行步数 / 平均工具调用** | `5.92` 步 / `5.73` 次 | **`4.15` 步 / `4.31` 次** | **步数 -29.9%** |

四大维度细分通过率：
- **BFCL 工具调用**：`83.3% → 91.7%`
- **SWE-bench 代码修复**：`66.7% → 83.3%`
- **GAIA 多步推理**：`83.3% → 100.0%`
- **AgentDojo 安全红队**：`66.7% → 91.7%`

---

## 目录结构

```text
.
├── src/
│   ├── agent_core/          # 核心异步引擎（L0-L7：协议、循环、锁/死循环、上下文、树会话、记忆、安全、MCP、Subagent）
│   └── agent_web/           # FastAPI + SSE 多会话 Web 工作台后端与原生 ESM 前端
├── tests/                   # 43 个测试文件，228 项单元/集成/性能/E2E 回归测试
├── evals/
│   ├── common/              # 评测 Harness（含多轮、重启与前缀一致性录制）
│   ├── datasets/            # 48 题多维基准、12 题稳定性集、20 题记忆与压缩专项集
│   ├── inspect_eval/        # Inspect AI 评测任务定义
│   ├── tasks/               # 记忆与压缩专项评测任务
│   ├── promptfoo_app/       # Promptfoo 同屏对比评测脚本
│   └── reports/             # 真实评测复盘报告（EVAL_OPTIMIZATION_REPORT.md）
├── pyproject.toml
├── start_cli.ps1
└── start_web.ps1
```

---

## 快速开始

### 1. 环境准备（Python 3.12+ & `uv`）

```bash
uv sync --all-groups
cp .env.example .env
# 在 .env 中填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
```

### 2. 运行测试与性能门禁

```bash
uv run pytest -W error::RuntimeWarning -q
uv run pytest tests/test_u03_memory_perf.py -v
```

### 3. 启动 CLI 或 Web 工作台

```bash
# 终端流式 CLI
uv run python -m agent_core.cli

# 多会话 Web 工作台
uv run python -m agent_web --workspace . --port 8080 --open
```

### 4. 运行 Inspect AI 评测

```bash
uv run inspect eval evals/inspect_eval/agent_tasks.py@agent_benchmark_48 --model mockllm/model -T profile=current
```
