"""Example 2: One-click workspace scanning (`scan="./examples/sample_tools"`)."""

import asyncio
from pathlib import Path

from oneclick_harness import Agent


async def main() -> None:
    tools_dir = Path(__file__).parent / "sample_tools"
    agent = Agent(
        "claude-sonnet-4",
        api_key="sk-ant-demo",
        scan=tools_dir,  # Auto-discovers Python tools, mcp.json, and SKILL.md!
    )

    print("Core frozen tools:", [t.name for t in agent.registry.core_specs()])
    print("Deferred catalog:", [t.name for t in agent.registry.deferred_specs()])
    if agent.scan_report:
        print("Discovered MCP servers:", [s.name for s in agent.scan_report.mcp_servers])
        print("Discovered Skills:", [s.name for s in agent.scan_report.skills])


if __name__ == "__main__":
    asyncio.run(main())
