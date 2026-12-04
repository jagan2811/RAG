"""Token prices for cost estimates (USD per million tokens: input, output).

Anthropic first-party API list prices. Update here if prices change or you
use another provider. Models missing from this table show no cost estimate.
"""

PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def cost_usd(model: str | None, input_tokens: int, output_tokens: int,
             cache_read: int = 0, cache_write: int = 0) -> float | None:
    price = PRICES.get(model or "")
    if not price:
        return None
    billed_in = input_tokens + 1.25 * cache_write + 0.1 * cache_read
    return billed_in / 1e6 * price[0] + output_tokens / 1e6 * price[1]
