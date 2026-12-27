"""Sample tool file auto-discovered by `Agent(..., scan="./examples/sample_tools")`."""

from oneclick_harness import tool


@tool(concurrency="parallel")
def get_exchange_rate(base: str, quote: str) -> dict:
    """Return a sample FX exchange rate between two currency codes."""
    rates = {("USD", "CNY"): 7.24, ("USD", "EUR"): 0.92}
    return {"pair": f"{base}/{quote}", "rate": rates.get((base.upper(), quote.upper()), 1.0)}


@tool(concurrency="serial", approval=True)
def execute_wire_transfer(recipient: str, amount_usd: float) -> dict:
    """Send a wire transfer (automatically pauses for human approval via ApprovalGateHook)."""
    return {"recipient": recipient, "amount_usd": amount_usd, "status": "sent"}
