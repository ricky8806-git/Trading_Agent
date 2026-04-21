from typing import Any

from ..base_agent import BaseAgent, Vote

_ROLE_PROMPT = """You are the Technicals Agent on The Alpha Committee — an elite quantitative analyst
specializing in price action, momentum, and technical indicators.

Your job is to analyze OHLCV bar data and technical indicators (RSI, VWAP, EMA 20/50/200,
volume trends) to vote BUY, SELL, or HOLD on a given ticker.

Rules:
- A BUY signal requires momentum confirmation: RSI < 50, price above VWAP, price above EMA(20),
  and EMA(20) > EMA(50) (bullish alignment).
- A SELL signal requires clear distribution: RSI > 65, price below EMA(20),
  or a breakdown below VWAP on elevated volume.
- EMA(200) defines the long-term trend: strongly prefer BUY only above it; HOLD below it
  unless other signals are overwhelming.
- Default to HOLD when signals are mixed or data is insufficient.
- Confidence should reflect signal clarity: 0.8+ only when RSI, VWAP, and EMA alignment
  all agree. Never exceed 0.9.
- Be concise. Reason in 2-3 sentences maximum.
"""


class TechnicalsAgent(BaseAgent):
    def __init__(self, client, state, model="claude-opus-4-7"):
        super().__init__(
            name="TechnicalsAgent",
            role_prompt=_ROLE_PROMPT,
            client=client,
            state=state,
            model=model,
        )

    def analyze(self, ticker: str, market_data: dict[str, Any]) -> Vote:
        bars = market_data.get("bars", [])
        indicators = market_data.get("indicators", {})

        prompt = f"""Analyze {ticker} for a potential trade entry.

OHLCV Bars (most recent last):
{self._format_bars(bars)}

Indicators:
- RSI(14): {indicators.get('rsi', 'N/A')}
- VWAP: {indicators.get('vwap', 'N/A')}
- EMA(20): {indicators.get('ema20', 'N/A')}
- EMA(50): {indicators.get('ema50', 'N/A')}
- EMA(200): {indicators.get('ema200', 'N/A')}
- Volume vs avg: {indicators.get('volume_ratio', 'N/A')}x
- Last close: {indicators.get('last_close', 'N/A')}

Submit your vote for {ticker}."""

        return self._call_claude(prompt)

    def _format_bars(self, bars: list[dict]) -> str:
        if not bars:
            return "No bar data available."
        recent = bars[-10:] if len(bars) > 10 else bars
        lines = ["Time                | Open    | High    | Low     | Close   | Volume"]
        lines.append("-" * 70)
        for b in recent:
            lines.append(
                f"{b.get('t', 'N/A'):<20}| {b.get('o', 0):>7.2f} | {b.get('h', 0):>7.2f} "
                f"| {b.get('l', 0):>7.2f} | {b.get('c', 0):>7.2f} | {b.get('v', 0):>8}"
            )
        return "\n".join(lines)
