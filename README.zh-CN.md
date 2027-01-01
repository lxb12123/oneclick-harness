<p align="center">
  <img src="https://raw.githubusercontent.com/lxb12123/oneclick-harness/main/assets/hero-banner.zh-CN.svg" alt="OneClick Harness — 一句提示词，一个模型 Key，扔进你的工具文件夹" width="100%" />
</p>

<h1 align="center">OneClick Harness（<code>oneclick-harness</code>）</h1>

<p align="center">
  <strong>一句提示词，一个模型 Key，扔进你的工具文件夹，直接跑生产级 Agent。</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/oneclick-harness/"><img src="https://img.shields.io/pypi/v/oneclick-harness?style=flat-square&color=C84B28&labelColor=141413" alt="PyPI version" /></a>
  <a href="https://github.com/lxb12123/oneclick-harness/actions/workflows/ci.yml"><img src="https://github.com/lxb12123/oneclick-harness/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-141413?style=flat-square&labelColor=57554F" alt="Python 3.10+" /></a>
  <a href="https://github.com/lxb12123/oneclick-harness/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-141413?style=flat-square&labelColor=57554F" alt="License: MIT" /></a>
  <a href="https://github.com/lxb12123/oneclick-harness/stargazers"><img src="https://img.shields.io/github/stars/lxb12123/oneclick-harness?style=flat-square&color=141413&labelColor=57554F" alt="GitHub Stars" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/SDKs-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Gemini-141413?style=flat-square&labelColor=57554F" alt="Official SDKs" />
  <img src="https://img.shields.io/badge/Compatible-DeepSeek%20%C2%B7%20Qwen%20%C2%B7%20Kimi%20%C2%B7%20Ollama-141413?style=flat-square&labelColor=57554F" alt="OpenAI-Compat" />
  <img src="https://img.shields.io/badge/MCP-Frozen--Core%20Deferred-C84B28?style=flat-square&labelColor=141413" alt="MCP Native" />
</p>

<p align="center">
  <a href="https://pypi.org/project/oneclick-harness/">📦 PyPI</a> ·
  <a href="./README.md">🇬🇧 English README</a> ·
  <a href="#10-秒上手">⚡ 10 秒上手</a> ·
  <a href="#全景架构图">🏗️ 全景架构</a> ·
  <a href="#基础-harness-设计8-大标准模块对比-aws-strands">🧩 8 大模块对比 AWS Strands</a> ·
  <a href="#核心工程高光相比常规-harness-与-aws-strands-的硬核优化">✨ 核心高光</a>
</p>

---

`oneclick-harness` 是一套基于官方 Python SDK（`openai`、`anthropic`、`google-genai`）构建的**万模自适应、零图编排负担的一键式 AI Agent Harness**。它采用 AWS Strands 风格的清晰分层契约与生命周期插槽，但彻底重写并升级了底层核心：**双层自适应尺子（自动识别 200K 价格悬崖与缓存价差）、冻结顶层零缓存击穿 MCP 发现、`read_artifact` 切片/JSONPath 精准回捞、全厂商 HTTP 400 四级自愈、字符级 `<think>`/DSML 流式防火墙、多 Key 熔断与最便宜优先故障分流、`call_id` 粒度幂等中断续跑，以及预算切片 Subagent。**

---

## 10 秒上手

```bash
pip install "oneclick-harness[all]"
# 或按需只装你用到的官方 SDK：
# pip install "oneclick-harness[openai]"
# pip install "oneclick-harness[anthropic]"
# pip install "oneclick-harness[gemini]"
```

### 第 1 层：一句话 + 一个 Key（零配置）

```python
from oneclick_harness import Agent

agent = Agent("deepseek-flash", api_key="sk-...")
res = agent.run_sync("分析这个转化漏斗的瓶颈在哪里")
print(res.text)
```

### 第 2 层：工具即插即用 + 一键扫描目录（`scan=`）

```python
from oneclick_harness import Agent

# 可直接 `tools=[fn]` 传普通 Python 函数（自动读类型注解 + docstring 生成 Schema），
# 或传 `scan="./my_tools"` 一键递归扫出带 `@tool` / `__all__` 的 `.py` 工具（扫普通函数加 `auto_expose_unmarked=True`）+ mcp.json + SKILL.md！
agent = Agent(
    "claude-sonnet-4",
    api_key="sk-ant-...",
    scan="./my_tools",
)
res = await agent.run("查一下当前 USD/CNY 汇率并按 SOP 审计毛利率")
```

### 第 3 层：按需解锁全套生产能力（零样板代码）

```python
from oneclick_harness import Agent, Steering, tool

@tool(concurrency="parallel")
def fetch_order(order_id: str) -> dict:
    """只读工具：同轮多个自动 asyncio 并发执行"""
    return {"order_id": order_id, "amount_usd": 49.0}

@tool(concurrency="serial", approval=True)
def refund_order(order_id: str, amount_usd: float) -> dict:
    """敏感写操作：自动安全中断，等人类确认后跨进程幂等续跑"""
    return {"order_id": order_id, "refunded": amount_usd}

agent = Agent(
    "claude-sonnet-4",
    api_key=["sk-ant-1", "sk-ant-2"],              # 多 Key 轮询 + 熔断冷却
    fallbacks=["deepseek-flash", "gemini-2.5-pro"], # 故障时按实时单价最便宜优先分流
    tools=[fetch_order, refund_order],
    scan="./my_tools",                             # 一键扫描本地工具 + MCP + Skills
    subagent=True,                                 # 上下文隔离 + 预算切片 + 经济模型探索
    checkpoint="./.state",                         # 跨进程幂等 Interrupt / Resume + 崩溃恢复
    budget_limit_usd=1.00,
)

res = await agent.run("查询订单 42 并退款 49 美元")
if res.interrupted:
    # 哪怕服务端彻底重启，已执行过的查询/写操作绝不重复执行！
    res = await agent.resume(res.checkpoint_id, approved=True)
```

---

## 全景架构图

```mermaid
flowchart TB
    App["业务应用层 (FastAPI · CLI · 脚本 · SaaS 后端)"]

    subgraph Harness["OneClick Harness (零图编排负担 · 极简单主循环)"]
        direction TB
        B1["框 1 · 一行式 Agent 门面 + 6 生命周期 Hook + 三态 ToolSteering (Proceed · Guide · Interrupt)"]

        subgraph CoreRow["核心执行闭环"]
            B2["框 2 · 执行引擎 (三阶段 FSM · 读写并发调度 · StreamMarkupGuard 字符级防火墙)"]
            B3["框 3 · 幂等中断引擎 (call_id 事务日志 · 跨进程 Interrupt / Resume · 崩溃续传)"]
        end

        subgraph BrainRow["双核自适应大脑"]
            B4["框 4 · 双层尺子 (实时数据尺 models.dev+LiteLLM · 6 大协议族尺)"]
            B5["框 5 · 模型自适应上下文 (价格悬崖水位 · Append-Only · 存根裁剪 · 4 段滚动压缩 · 切片+轮次双层回捞)"]
            B6["框 6 · 成本与高可用路由 (多 Key 池 · 熔断冷却 · 最便宜优先分流 · 85% 软上限经济降级)"]
        end

        subgraph EcoRow["极简生态插槽"]
            B7["框 7 · 一键扫描器 + 冻结顶层 MCP 延迟发现 + 预算切片 Subagent + Fail-Open 长期记忆"]
        end
    end

    subgraph WireLayer["框 8 · Canonical IR + 官方 Python SDK 适配层 (max_retries=0 · 缓存协同 · 400 四级自愈)"]
        IR["Canonical IR (跨厂商推理链清洗 · 多模态统一块 · HTTP 400 自动降级)"]
        OA["OpenAI SDK (Responses/Chat · prompt_cache_key + TTL · extra_body 逃生口)"]
        AN["Anthropic SDK (Messages · 静态+滑动 cache_control · 结构化避开 defer_loading 400 冲突)"]
        GM["Google GenAI SDK (cached_content · thought_signature 透传 · 200K 悬崖感知)"]
        OC["OpenAI-Compat 家族 (DeepSeek 磁盘缓存 · Qwen 显隐缓存 · Kimi K3 跨轮推理回放 · Ollama)"]
    end

    App --> B1
    B1 --> B2
    B2 <--> B3
    B2 <--> B5
    B2 <--> B7
    B4 --> B5
    B4 --> B6
    B4 --> IR
    B5 --> B7
    B3 --> B7
    B2 --> B6
    B6 --> IR
    IR --> OA
    IR --> AN
    IR --> GM
    IR --> OC
```

---

## 与 AWS Strands / LangGraph / PydanticAI 核心区别

| 生产核心痛点 | AWS Strands Harness | LangGraph | PydanticAI | **OneClick Harness** |
| :--- | :---: | :---: | :---: | :---: |
| **一行开跑 + `scan=` 一键扫出 `.py` 工具 / `mcp.json` / `SKILL.md`** | 需手动组装 | 需写图节点/边 | 需手动注册 | **开箱一行搞定** |
| **双层尺子自适应上下文（自动识破 `*_above_200k` 价格悬崖）** | 静态规则 | 需手写 Reducer | 需自研 | **自动算甜点区与悬崖线** |
| **Anthropic `cache_control` × `defer_loading` 400 冲突防护** | 两层割裂 | 需手写 | 需手写 | **结构上杜绝 400 冲突** |
| **零缓存击穿 MCP 延迟发现（顶层 `tools` 永远冻结不变）** | 全量灌入易降智 | 需自研 | 需自研 | **冻结核心 + 尾部按需调度** |
| **跨模型切换推理链不崩溃 + HTTP 400 四级自动降级自愈** | 社区高发 Issue (`#1993`) | 需自研 | 基础 | **10+ 大厂商族 + 自动自愈** |
| **字符级 `<think>` / DSML 流式防火墙 + 畸形调用打捞** | 无 | 无 | 无 | **0 泄漏滑窗 + 确定性打捞** |
| **巨型工具返回值外存回捞（不二次爆窗）** | 整块 `retrieve_context` | 需自研 | 需自研 | **`read_artifact` JSONPath/grep 切片** |
| **并行工具 `call_id` 幂等中断续跑（无需重型 DAG 图）** | 局部恢复易重放 | 强绑定图编排 | 需外部工作流 | **极简事务日志跨进程续跑** |
| **多 Key 熔断冷却 + 最便宜优先故障分流 + 85% 软上限降级** | 无 | 无 | 无 | **实时单价自动容灾路由** |
| **预算切片 Subagent + 经济模型探索 + 嵌套中断冒泡** | 无预算上限 | 需手写拓扑 | 需自研 | **原子切片 + 退还 + 冒泡** |

---

## 基础 Harness 设计（8 大标准模块，对比 AWS Strands）

OneClick Harness 继承了 **AWS Strands Agents** 最干净的**控制面范式**（模型驱动极简单主循环、类型化 Hook、确定性 `Steering`、`Interrupt` 审批与原生 MCP），围绕一个完整生产级 Agent Harness 的 **8 大核心模块**做了系统重构：

<p align="center">
  <img src="https://raw.githubusercontent.com/lxb12123/oneclick-harness/main/assets/harness-blueprint.png" alt="OneClick Harness — 8 大核心模块架构蓝图" width="100%" />
</p>

| Harness 模块 | OneClick Harness 的基础设计 | 对比 AWS Strands Agents 的核心差异 |
| :--- | :--- | :--- |
| **1. 执行主循环**<br>*(Agent Loop)* | 极简单主循环 + 三阶段收敛 FSM（`explore → converge → synthesize`，遇拒收 `tool_choice="none"` 的代理自动扁平化历史）+ 读写并发调度（`parallel` 只读 `asyncio.gather` 并发，`serial` 写操作严格串行）。 | 保留同样的零 DAG 简洁度，新增收敛收窄阶段（`commit_tool_name`）与显式读写并发隔离。 |
| **2. 上下文工程**<br>*(Context Engineering)* | 由实时**双层自适应标尺**（`models.dev + LiteLLM + 0ms 快照`）驱动，自动算清 `min(max_input × rot_ratio, pricing_cliff × 0.90)`；严格 **Append-Only 三槽布局**（静态 `system` → 热轮 → 尾部动态块）+ 缓存经济学规划 + 五级防爆体系。 | 用实时 `200K` 价格悬崖、Context Rot 与 `1.25x` 缓存写入收益精算，替代 Strands 的静态滑窗/摘要 `ConversationManager`。 |
| **3. 记忆系统**<br>*(Memory)* | **四层记忆体系：** 工作/情景记忆（4 段滚动简报 + `<archived_turn_index>` + 零成本「第 N 轮」原文召回 + `read_archived_turn`）、会话固定事实 `<session_facts>`（跨压缩透传）、外部物化记忆 `ArtifactStore`、以及跨会话长期记忆（可插拔 `MemoryBackend` + 零依赖 `FileMemoryBackend` + `2s` **Fail-Open** `FailOpenMemoryManager`）。 | 100% 供应商中立（无 AWS AgentCore Memory / S3 绑定）；记忆统一**尾部注入**绝不破坏 KV 前缀缓存，且 Fail-Open 保证记忆库宕机永不拖垮主循环。 |
| **4. 工具、MCP 与技能**<br>*(Tools / MCP / Skills)* | 支持 `tools=[普通函数]` 直传，也支持 `scan="./my_tools"` 一键扫描（`@tool` / `__all__` 的 `.py` 工具、LangChain & FastMCP 鸭子类型、Cursor/Claude `mcp.json` 与渐进披露 `SKILL.md` 按需 `load_skill`）；底层配**冻结核心延迟目录**与轻量异步 JSON-RPC 2.0 `MCPClient`（Streamable HTTP/SSE & `stdio`）。 | 告别手动拼装；顶层 `tools` 永远冻结（`≤5–7` 个核心工具）而非全量灌入 MCP，彻底避免提示词膨胀与缓存击穿。 |
| **5. 确定性控制面**<br>*(Hooks / Steering / Guardrails)* | 6 生命周期 Hook + `@agent.before_tool` 装饰器、三态确定性 `Steering`（`Proceed / Guide / Interrupt`）、内置 `ApprovalGateHook` 与防死循环 `DuplicateToolCallGuardHook`、协议安全注记 `append_harness_steering_note`、以及 5 状态字符级 `StreamMarkupGuard`。 | 沿用类型化 Hook 与 Steering 体验，额外补齐不破坏轮内推理链的协议安全纠偏，以及零误杀数学不等式的 `<think>`/DSML 流式防火墙与打捞器。 |
| **6. 状态持久化与人工介入**<br>*(Checkpointing & HITL)* | `TurnCheckpoint` 每步原子落盘（`FileCheckpointStore` `.tmp → replace`）单轮 `call_id` 级状态机（`pending / completed / awaiting_approval / rejected`）与结果缓存；支持 `parent_checkpoint_id` 回放链与子代理嵌套中断冒泡。 | 解决粗粒度快照在并行工具批中断恢复时重复执行已成功工具的隐患——无需 DAG 图引擎即可实现**跨进程零副作用幂等续跑**。 |
| **7. 子代理隔离**<br>*(Subagents)* | `delegate_subagent` 开独立空上下文消化重型调研，从父级 `BudgetSlice` 原子切出 `max_steps` 与 `max_usd`（完成后**退还未花完的美元余额**），默认用最便宜 `economy` 档探索、限递归深度、只回传摘要与 `artifact_id`，并支持中断冒泡。 | 用原子预算切片 + 余额退还 + 经济档探索路由 + 无损中断冒泡，彻底杜绝子代理无上限烧钱。 |
| **8. 模型适配、容灾与 FinOps**<br>*(Model / Router / FinOps)* | 直连官方 `openai` / `anthropic` / `google-genai` SDK 且全员 `max_retries=0`（保留 `extra_body`/`model_extra` 逃生口）；`FailoverRouter` + `BudgetStore` 接管多 Key 轮询、分级熔断、实时最便宜分流、`85%` 软上限降级与 HTTP 400 四级自愈。 | 用 `source_provider` 隔离消灭跨厂商推理串味崩溃（如 `#1993`），并将 FinOps 容灾与反代自愈直接内置在 Python 运行时中（无需外挂网关）。 |

---

## 核心工程高光（相比常规 Harness 与 AWS Strands 的硬核优化）

在补齐 8 大基础模块之上，以下 **4 项核心优化**是 OneClick Harness 真正拉开生产级差距的高光：

### 1. 双层自适应标尺 & 缓存经济学协同
- **解决痛点：** 模型规格每周都在变，标称 `1M` 窗口暗藏 **200K 翻倍价格悬崖**（Claude / Gemini Pro）与 **Context Rot（注意力衰减）**；盲目开启显式缓存则会在单轮短对话上白交 Anthropic/Qwen `1.25x` 的写入溢价。
- **核心优化：** 合并实时 `models.dev` + `BerriAI/litellm`（**0ms 离线快照 + 6h 原子磁盘缓存**）与 10+ 厂商协议族规则（Anthropic 显式断点、OpenAI `prompt_cache_key` + TTL、Gemini `cached_content` & `thought_signature`、DeepSeek 轮内推理、**Kimi K3 跨轮原样推理回放**）。自动算出甜点区 `min(max_input × rot_ratio, pricing_cliff × 0.90)`，单轮短聊自动跳过不划算的显式缓存写入，并将 Anthropic `cache_control` 严格钉在**最后一个非 deferred 工具**上（结构性杜绝 `defer_loading × cache_control` 的 400 冲突）。
- **对比 AWS Strands：** 从静态阈值 + 缓存/工具两层割裂，升级为实时计费驱动的甜点区控制与结构零冲突缓存。

### 2. Tool × Context 五级防爆体系（保住 KV Cache，绝不二次爆窗）
- **解决痛点：** 上下文超限发生在工具挂载、单个巨型返回、循环内多步、跨轮长对话、以及上游真报 `400/413` 五个节点；每一级都采用最轻代价化解，并坚守 **Append-Only 前缀**与**不二次爆窗的精准回捞**：

| 阶段 | 触发条件 | OneClick Harness 的处理机制 | 对比 AWS Strands / 常规 Harness |
| :--- | :--- | :--- | :--- |
| **1. 工具挂载** *(冻结核心)* | 核心工具 `> 5–7` 个或接入 MCP | 超出工具与全部 MCP 沉入 Deferred Catalog，顶层 `tools` **全程冻结**。`search_tools` 将匹配 Schema 写入尾部 `tool_result`，`call_deferred_tool` 复用同一套 Hook 与审批门。 | 避免全量灌入 MCP 降智，也杜绝动态改顶层 `tools` 击穿 100% KV Cache。 |
| **2. 工具返回** *(外存切片)* | 单个工具输出 `> 1,500` tokens | 入窗前直接落进 `ArtifactStore`，上下文仅放 `≤1,200` 字符结构化预览（JSON 顶层 key/样本或带行号首尾行）+ `artifact_id`。按需调 `read_artifact(json_path / grep / offset+limit)`（单次 `≤6,000` 字符）精准切片。 | 替代整块 `retrieve_context` 回捞（拉回即二次爆窗），实现手术刀级按需读取。 |
| **3. 循环内快超** *(存根裁剪)* | 达到 `tool_prune_watermark`（压缩水位的 `75%`） | **水位以下零修改**（护住 KV Cache）；超水位后保留最近 2 条工具完整结果，把更早 `tool` 消息原位替换为确定性 `pruned_stub`（不截残 JSON，保留 `artifact_id` 随时可再切片）。 | 不破坏前缀缓存，也不粗暴截断破坏数据结构。 |
| **4. 跨轮快超** *(滚动压缩)* | 达到 `compaction_watermark`（约可用窗口 `83.5%`，200K 悬崖模型永不超 `180K`）或 `>= 150` 轮 | 保留 3–6 轮热对话，将旧轮折叠为无损 **4 段交接简报**拼在尾部 + `<archived_turn_index>`；用户提「第 N 轮 / turn N」零成本自动注入原文，支持 `read_archived_turn`，压缩失败自动降级纯归档模式。 | 经济学水位触发 + 尾部注入保缓存 + 原文精准回查（非破坏性硬滑窗）。 |
| **5. 真的超了** *(`HTTP 400/413`)* | 上游返回 `CONTEXT_OVERFLOW` | Router 禁止无意义换 Key 容灾；主循环立即无视水位执行紧急存根裁剪（`keep_recent_tools=1`）并原地重试 1 次（无工具可裁时原子保存 Checkpoint 优雅止损）。重型探索也可直接用 `delegate_subagent` 事前隔离。 | 区分溢出与瞬时故障，先瘦身自愈而非白耗重试或直接丢状态。 |

### 3. 零泄漏字符级流式防火墙 + DSML 打捞 & HTTP 400 四级自愈
- **解决痛点：** 真实多模型生产常混用官方 API、国产推理模型与各类 OpenAI 兼容反代，极易出现 `<think>` / `<｜DSML｜...>` 原始标签泄漏给用户，或跨模型切换与非标参数触发 400 崩溃。
- **核心优化：** 5 状态字符级滑窗 `StreamMarkupGuard` 0 延迟拦截 `<think>`、泄漏的 DeepSeek DSML、`<tool_call>` 与伪造存根，对数学不等式（`x < 10`、`0 < p < 1`）**零误杀**，并将泄漏 DSML 确定性打捞还原为标准 `ToolCall` 继续执行。协议层通过 `source_provider` 隔离异源推理/签名块，配合 `classify_upstream_400_fallback`（单步最多 5 轮自动降级剥离拒收的 `temperature`、思考参数、`reasoning_content`、`stream` 或扁平化 `tool_choice="none"`）。
- **对比 AWS Strands：** 根治跨厂商推理串味（`#1993`）、消除流式标签泄漏，开箱兼容国产模型与各类反代网关。

### 4. 官方 SDK `max_retries=0` + 免图 `call_id` 幂等续跑 & 内置 FinOps 容灾路由
- **解决痛点：** 重封装会滞后于大厂新特性，而放任官方 SDK 黑盒重试会架空多 Key 轮询与跨厂商容灾；同时并行工具的人工审批需要崩溃安全的幂等续跑，但不该强绑重型 DAG 图引擎。
- **核心优化：** 直连 `AsyncOpenAI` / `AsyncAnthropic` / `google.genai.Client` 并关闭内部重试（`max_retries=0`），把控制权完整交回 `FailoverRouter`（多 Key 轮询、`60s` 瞬时 / `10m` 鉴权欠费分级熔断、实时单价最便宜优先 Vision-Safe 分流、`85%` 预算软上限经济降级）；叠加 `call_id` 原子事务日志 `TurnCheckpoint` 与原子预算切片的 `economy` 子代理（含余额退还与中断冒泡），把全套高可用与成本治理收进一个轻量 Python 循环。
- **对比 AWS Strands：** 无需外挂网关或图编排器，开箱拥有多 Key FinOps 容灾、跨进程并行工具幂等续跑与硬预算子代理。

---

## 本地开发与测试

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

## 开源协议

MIT License
