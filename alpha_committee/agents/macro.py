from typing import Any

from ..base_agent import BaseAgent, Vote

_ROLE_PROMPT = """You are the Macro Agent on The Alpha Committee — a seasoned macro strategist
and fundamental analyst who reads both market-wide conditions and company fundamentals.

Your job is to assess the broader environment and determine whether conditions favor going long,
reducing exposure, or staying flat.

Rules:
- Vote BUY only when macro backdrop is constructive: S&P 500 trending above its 50-day,
  VIX below 20, and company fundamentals are sound.
- Vote SELL when macro deteriorates or fundamentals are deteriorating: rising VIX,
  sector rotation away, or weak financial ratios.
- Vote HOLD in ambiguous conditions or when macro/fundamental signals conflict.
- Confidence should reflect the strength of the combined macro + fundamental signal.
- If fundamental data is missing (N/A), focus on available macro context.
- Reason in 2-3 sentences maximum.
"""


class MacroAgent(BaseAgent):
    def __init__(self, client, state, model="claude-opus-4-7"):
        super().__init__(
            name="MacroAgent",
            role_prompt=_ROLE_PROMPT,
            client=client,
            state=state,
            model=model,
        )

    def analyze(self, ticker: str, market_data: dict[str, Any]) -> Vote:
        macro = market_data.get("macro", {})

        pe_ratio = macro.get("pe_ratio")
        revenue_growth = macro.get("revenue_growth")
        debt_to_equity = macro.get("debt_to_equity")

        # Safety Veto: structurally weak companies threaten 6-month alpha
        veto_reasons = []
        if debt_to_equity is not None and debt_to_equity > 2.0:
            veto_reasons.append(
                f"Debt-to-Equity {debt_to_equity:.2f} exceeds 2.0 (overleveraged)"
            )
        if revenue_growth is not None and revenue_growth < 0:
            veto_reasons.append(
                f"Revenue growth {revenue_growth * 100:.1f}% is negative (declining business)"
            )
        if veto_reasons:
            return Vote(
                agent_name=self.name,
                ticker=ticker,
                action="HOLD",
                confidence=0.85,
                reasoning=(
                    f"Safety Veto: {'; '.join(veto_reasons)}. "
                    "Avoiding structurally weak positions to protect 6-month alpha goal."
                ),
            )

        rev_pct = f"{revenue_growth * 100:.1f}%" if revenue_growth is not None else "N/A"

        prompt = f"""Assess the macro and fundamental environment for a potential {ticker} trade.

Market Context:
- SPY price: {macro.get('spy_price', 'N/A')}
- SPY vs SMA50: {macro.get('spy_vs_sma50', 'N/A')}
- VIX: {macro.get('vix', 'N/A')}
- Market regime: {macro.get('regime', 'unknown')} (bull / bear / sideways)
- {ticker} sector: {macro.get('sector', 'N/A')}
- Sector trend (30d): {macro.get('sector_trend', 'N/A')}
- Upcoming risk events: {macro.get('risk_events', 'None known')}

Company Fundamentals:
- P/E Ratio: {pe_ratio if pe_ratio is not None else 'N/A'}
- Revenue Growth (YoY): {rev_pct}
- Debt-to-Equity: {debt_to_equity if debt_to_equity is not None else 'N/A'}

Submit your macro-based vote for {ticker}."""

        return self._call_claude(prompt)
