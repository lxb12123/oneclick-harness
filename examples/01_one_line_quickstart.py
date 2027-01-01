"""Example 1: One-line, zero-config Agent startup with any model key."""

import os

from oneclick_harness import Agent


def main() -> None:
    # Works with any model + key:
    #   Agent("deepseek-flash", api_key="sk-...")
    #   Agent("claude-sonnet-4", api_key="sk-ant-...")
    #   Agent("gpt-5", api_key="sk-...")
    #   Agent("gemini-2.5-pro", api_key="AIza...")
    agent = Agent(
        "deepseek-flash",
        api_key=os.environ.get("DEEPSEEK_API_KEY", "sk-your-key"),
    )

    # Inspect the auto-resolved Dual-Layer Ruler profile (0ms, zero hardcoding):
    print("Resolved Profile:", agent.profile.display_name, "| provider:", agent.profile.provider)
    print(
        "Adaptive Window:",
        agent.budget.effective_window,
        "| Compaction Watermark:",
        agent.budget.compaction_watermark,
        "| Pricing Cliff:",
        agent.profile.pricing_cliff_tokens,
    )

    if os.environ.get("DEEPSEEK_API_KEY"):
        res = agent.run_sync("Give a 2-sentence explanation of Little's Law.")
        print("\nReply:", res.text)
        print("Usage:", res.usage)


if __name__ == "__main__":
    main()
