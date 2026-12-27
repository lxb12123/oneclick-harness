# OneClick Harness (`oneclick-harness`)

[中文文档](https://github.com/lxb12123/oneclick-harness/blob/main/README.zh-CN.md)

**One line. One API key. Drop in your tool folder.**  
A model-adaptive, zero-graph-boilerplate Python AI Agent Harness built on official vendor SDKs (`openai`, `anthropic`, `google-genai`) — combining **Strands-clean layered extensibility** with **production-hardened internals**: live pricing-cliff context control, prompt-cache breakpoint synergy, frozen-core zero-cache-busting MCP discovery, 4-level HTTP 400 self-healing, character-level `<think>`/DSML stream firewall, cheapest-first multi-key failover, `call_id`-granular idempotent `Interrupt/Resume`, and budgeted subagents.

---

## 10-Second Quickstart

```bash
pip install "oneclick-harness[all]"
# Or install only the official SDK(s) you use:
# pip install "oneclick-harness[openai]"
# pip install "oneclick-harness[anthropic]"
# pip install "oneclick-harness[gemini]"
```

### Level 1 — One Line, One Key (Zero Config)

```python
from oneclick_harness import Agent

agent = Agent("deepseek-chat", api_key="sk-...")
res = agent.run_sync("Analyze our checkout drop-off rate.")
print(res.text)
```

### Level 2 — Drop In Your Tools, `mcp.json`, and `SKILL.md` (`scan=`)

```python
from oneclick_harness import Agent

# Pass plain Python functions (type hints + docstrings -> automatic JSON Schema)
# OR point `scan=` at any directory containing `.py` tools, Cursor/Claude `mcp.json`, and `SKILL.md`!
agent = Agent(
    "claude-sonnet-4",
    api_key="sk-ant-...",
    scan="./my_tools",
)
res = await agent.run("Check USD/CNY rate and run margin audit.")
```

### Level 3 — Full Production Stack (Progressive Disclosure)

```python
from oneclick_harness import Agent, Steering, tool

@tool(concurrency="parallel")
def fetch_order(order_id: str) -> dict:
    """Fetch order details concurrently with other read tools."""
    return {"order_id": order_id, "amount_usd": 49.0}

@tool(concurrency="serial", approval=True)
def refund_order(order_id: str, amount_usd: float) -> dict:
    """Refund an order — pauses cleanly for human approval."""
    return {"order_id": order_id, "refunded": amount_usd}

agent = Agent(
    "claude-sonnet-4",
    api_key=["sk-ant-1", "sk-ant-2"],              # Multi-key round-robin + circuit breaker
    fallbacks=["deepseek-chat", "gemini-2.5-pro"], # Cheapest-first live-priced failover
    tools=[fetch_order, refund_order],
    scan="./my_tools",                             # Auto-scan local tools, MCP, Skills
    subagent=True,                                 # Isolated context + budget slicing + economy tier
    checkpoint="./.state",                         # Cross-process idempotent Interrupt / Resume
    budget_limit_usd=1.00,
)

res = await agent.run("Fetch order #42 and refund $49.")
if res.interrupted:
    # Even after a full server restart, already-completed read/write calls are NEVER re-executed!
    res = await agent.resume(res.checkpoint_id, approved=True)
```

---

## Architecture Overview

```mermaid
flowchart TB
    App["Your Application (FastAPI · CLI · Script · SaaS Backend)"]

    subgraph Harness["OneClick Harness (Zero Graph Boilerplate · Single Clean Loop)"]
        direction TB
        B1["1. One-Line Agent Facade + Lifecycle Hooks + 3-State ToolSteering (Proceed · Guide · Interrupt)"]

        subgraph CoreRow["Core Execution Engine"]
            B2["2. Agent Loop FSM (Explore · Converge · Synthesize · Parallel Read / Serial Write · StreamMarkupGuard)"]
            B3["3. Idempotent Turn Checkpointer (call_id State Machine · Cross-Process Interrupt/Resume · Crash Recovery)"]
        end

        subgraph BrainRow["Model-Adaptive Brain"]
            B4["4. Dual-Layer Ruler (Live Data Ruler: models.dev+LiteLLM · 6 Family Protocol Rulers)"]
            B5["5. Adaptive Context Engine (Pricing-Cliff Watermark · Append-Only · Stub Pruning · 4-Section Compaction · Slice+Turn Recall)"]
            B6["6. Cost & Reliability Router (Multi-Key Pool · Circuit Breaker · Cheapest-First Failover · 85% Soft-Cap Degrade)"]
        end

        subgraph EcoRow["Pluggable Ecosystem Slots"]
            B7["7. One-Click Scanner + Frozen-Core Deferred MCP + Budgeted Subagent + Fail-Open Memory"]
        end
    end

    subgraph WireLayer["8. Canonical IR + Official Python SDK Adapters (max_retries=0 · Cache Synergy · 400 Self-Healing)"]
        IR["Canonical IR (Cross-Provider Reasoning Sanitizer · 4-Level HTTP 400 Auto-Recovery)"]
        OA["OpenAI SDK (Responses/Chat · prompt_cache_key + TTL · extra_body escape hatch)"]
        AN["Anthropic SDK (Messages · Static+Sliding cache_control · Zero defer_loading Conflict)"]
        GM["Google GenAI SDK (cached_content · thought_signature passback · 200K Cliff Aware)"]
        OC["OpenAI-Compat Pool (DeepSeek Disk Cache · Qwen Dual Cache · Kimi K3 Verbatim Replay · Ollama)"]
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

## Single-Turn Execution & Idempotent Interrupt Flow

```mermaid
sequenceDiagram
    participant U as Application
    participant H as Harness Loop + Hooks
    participant C as Adaptive Context Engine
    participant R as Router + Official SDK Adapter
    participant T as Tools / MCP / Subagent

    U->>H: run(prompt) or resume(checkpoint_id, approved=True)
    H->>C: Assemble Append-Only prefix + Model-Specific CachePlan (respecting Pricing Cliff)
    H->>R: Route via healthy multi-key pool (cheapest-first failover on 429/5xx)
    R-->>H: Stream chunks filtered by StreamMarkupGuard (auto-rescues leaked DSML & heals 400s)

    loop Each tool_call (tracked per call_id)
        H->>H: Evaluate BeforeToolCall Hook (ToolSteering)
        alt Proceed
            H->>T: Run parallel read tools concurrently / serial write tools in order
            T-->>C: Offload >1,500-token outputs to ArtifactStore -> inject preview + read_artifact ID
        else Guide
            H-->>C: Skip execution & feed protocol-safe steering note back to LLM
        else Interrupt
            H->>H: Atomically persist completed + awaiting_approval call_id states to disk
            H-->>U: Return stop_reason="interrupt" + checkpoint_id (process can exit safely)
        end
    end

    H-->>U: Clean final answer + exact USD usage + checkpoint_id
```

---

## Why OneClick Harness vs. AWS Strands / LangGraph / PydanticAI?

| Production Challenge | AWS Strands Harness | LangGraph | PydanticAI | **OneClick Harness** |
| :--- | :---: | :---: | :---: | :---: |
| **1-Line Startup + `scan=` Auto-Discovery (`.py` + `mcp.json` + `SKILL.md`)** | Manual wiring | Graph boilerplate | Manual wiring | **Built-in 1-line** |
| **Live Pricing-Cliff Context Control (`models.dev + LiteLLM` Data Ruler)** | Fixed heuristics | Manual reducers | Manual | **Auto-detects `*_above_200k` cliffs** |
| **Anthropic `cache_control` vs `defer_loading` HTTP 400 Prevention** | Separate layers | Manual | Manual | **Structurally conflict-free** |
| **Zero-Cache-Busting MCP Discovery (Frozen Top-Level `tools`)** | Injects all tools upfront | Manual | Manual | **Frozen Core + Tail Schema Dispatch** |
| **Cross-Provider Reasoning Isolation & 4-Level HTTP 400 Self-Healing** | Cross-model bugs (`#1993`) | Manual | Basic | **10 Vendor Families + Auto-Recovery** |
| **Char-Level `<think>` / DSML Stream Firewall + Rescue** | None | None | None | **0-leak sliding window + rescue** |
| **Bulky Output Recall Without Re-Bloating Context** | Whole-blob `retrieve_context` | Manual | Manual | **Precision `read_artifact` (JSONPath/grep/slice)** |
| **Parallel Tool `call_id` Idempotent Interrupt/Resume (No Graph Required)** | Partial snapshot issues | Requires DAG graph | External workflow | **Lightweight Turn Transaction Log** |
| **Cheapest-First Multi-Key Failover + Circuit Breaker + Soft-Cap Degrade** | None | None | None | **Built-in Live-Priced Router** |
| **Scoped Subagent With Budget Slicing, Economy Tier & Interrupt Bubbling** | Unbounded budget | Manual graph topology | Manual | **Atomic Budget Slice + Bubbling** |

---

## Core Engineering Highlights

1. **Dual-Layer Adaptive Ruler (Zero Hardcoded Model Tables)**
   - **Data Ruler**: merges `models.dev` + `BerriAI/litellm` (with 0ms bundled offline snapshot + 6h disk cache) to auto-extract `max_input`, `max_output`, real-time USD pricing, `cache_read_ratio`, `cache_write_ratio`, and **`pricing_cliff_tokens`** from `*_above_200k_tokens` fields.
   - **Family Protocol Ruler**: encodes wire-level rules across 6+ families — Anthropic explicit breakpoints, OpenAI `prompt_cache_key`, Gemini `cached_content` & `thought_signature`, DeepSeek intra-turn `reasoning_content`, and **Kimi K3 verbatim multi-turn reasoning replay**.
2. **Frozen Core + Ephemeral Dispatch (Zero Cache-Busting MCP)**
   - Dynamically appending discovered MCP tools to the top-level `tools` array invalidates 100% of your prior KV Prefix Cache. OneClick Harness keeps top-level `tools` frozen across all turns: `search_tools` returns schemas into the tail `tool_result`, and `call_deferred_tool` validates & executes them through the exact same Hooks and Approval Gates.
3. **Official SDKs Without Losing Control**
   - Every official SDK (`AsyncOpenAI`, `AsyncAnthropic`, `google.genai.Client`) runs with `max_retries=0`, handing full retry, key rotation, circuit-breaker cooldown, and cheapest-first failover ownership to `FailoverRouter`, while using `extra_body` / `model_extra` escape hatches for non-standard vendor reasoning fields.

---

## Development & Tests

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

## License

MIT © 2026 OneClick Harness Contributors
