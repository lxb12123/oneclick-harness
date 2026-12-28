# OneClick Harness（`oneclick-harness`）

[English README](./README.md)

**一句提示词，一个模型 Key，扔进你的工具文件夹，直接跑生产级 Agent。**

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

agent = Agent("deepseek-chat", api_key="sk-...")
res = agent.run_sync("分析这个转化漏斗的瓶颈在哪里")
print(res.text)
```

### 第 2 层：工具即插即用 + 一键扫描目录（`scan=`）

```python
from oneclick_harness import Agent

# 传普通 Python 函数（自动读类型注解 + docstring 生成 Schema），
# 或直接传 `scan="./my_tools"`：一键递归扫出全部 Python 工具 + mcp.json + SKILL.md！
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
    fallbacks=["deepseek-chat", "gemini-2.5-pro"], # 故障时按实时单价最便宜优先分流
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
| **跨模型切换推理链不崩溃 + HTTP 400 四级自动降级自愈** | 社区高发 Issue | 需自研 | 基础 | **10 大厂商族 + 自动自愈** |
| **字符级 `<think>` / DSML 流式防火墙 + 畸形调用打捞** | 无 | 无 | 无 | **0 泄漏滑窗 + 确定性打捞** |
| **巨型工具返回值外存回捞（不二次爆窗）** | 整块 `retrieve_context` | 需自研 | 需自研 | **`read_artifact` JSONPath/grep 切片** |
| **并行工具 `call_id` 幂等中断续跑（无需重型 DAG 图）** | 局部恢复易重放 | 强绑定图编排 | 需外部工作流 | **极简事务日志跨进程续跑** |
| **多 Key 熔断冷却 + 最便宜优先故障分流 + 85% 软上限降级** | 无 | 无 | 无 | **实时单价自动容灾路由** |
| **预算切片 Subagent + 经济模型探索 + 嵌套中断冒泡** | 无预算上限 | 需手写拓扑 | 需自研 | **原子切片 + 退还 + 冒泡** |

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
