"""Example 3: Multi-Key Cheapest-First Failover, Hooks, Budgeted Subagent, and Cross-Process Resume."""

import asyncio
import os

from oneclick_harness import Agent, Steering, tool


@tool(concurrency="parallel")
def lookup_order(order_id: str) -> dict:
    """Look up order details (runs concurrently with other read tools)."""
    return {"order_id": order_id, "amount_usd": 49.0, "status": "delivered"}


@tool(concurrency="serial", approval=True)
def issue_refund(order_id: str, amount_usd: float) -> dict:
    """Issue a real refund (pauses for human approval; idempotent across restarts)."""
    return {"order_id": order_id, "refunded_usd": amount_usd, "status": "refunded"}


async def main() -> None:
    agent = Agent(
        "claude-sonnet-4",
        api_key=os.environ.get("ANTHROPIC_API_KEY", "sk-ant-demo"),
        fallbacks=["deepseek-flash", "gemini-2.5-pro"],  # Cheapest healthy model picked first on failover
        tools=[lookup_order, issue_refund],
        subagent=True,
        checkpoint="./.state",
        budget_limit_usd=0.50,
    )

    @agent.before_tool
    def guard_large_refunds(event):
        if event.call.name == "issue_refund" and float(event.call.arguments.get("amount_usd", 0)) > 500:
            return Steering.guide("Refund exceeds $500 automated limit; ask manager first.")
        return Steering.proceed()

    print("Agent initialized with cheapest-first failover, approval gate, and file checkpointer.")
    print("Primary profile:", agent.profile.model, "-> cliff:", agent.profile.pricing_cliff_tokens)


if __name__ == "__main__":
    asyncio.run(main())
