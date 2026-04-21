import logging
from datetime import date
from typing import Any

from ..base_agent import BaseAgent, Vote

logger = logging.getLogger(__name__)

_ROLE_PROMPT = """You are the Risk Agent on The Alpha Committee — the portfolio's last line of defense.

Your job is to assess position sizing, portfolio exposure, and drawdown risk before any trade fires.

Rules:
- If the portfolio has already hit its 2% max daily drawdown hard-stop, you MUST vote HOLD
  with confidence 1.0 — this veto cannot be overridden by other agents.
- Vote HOLD if open positions already exceed 80% of portfolio value (overexposure).
- Vote BUY only when risk metrics are healthy: daily drawdown < 1%, open exposure < 60%.
- Vote SELL if a single position has drifted to > 25% of portfolio (concentration risk).
- Confidence 1.0 on a HOLD veto means you are certain — do not soften this.
- Reason in 2-3 sentences maximum.
"""

MAX_DAILY_DRAWDOWN = 0.02  # 2%


class RiskAgent(BaseAgent):
    def __init__(self, client, state, model="claude-opus-4-7"):
        super().__init__(
            name="RiskAgent",
            role_prompt=_ROLE_PROMPT,
            client=client,
            state=state,
            model=model,
        )

    def analyze(self, ticker: str, market_data: dict[str, Any]) -> Vote:
        if self._check_max_drawdown():
            logger.warning("RiskAgent: max daily drawdown hit — vetoing all new entries")
            return Vote(
                agent_name=self.name,
                ticker=ticker,
                action="HOLD",
                confidence=1.0,
                reasoning=(
                    "Hard-stop triggered: portfolio daily drawdown has reached or exceeded "
                    f"the {MAX_DAILY_DRAWDOWN:.0%} maximum. No new entries until tomorrow."
                ),
            )

        portfolio = market_data.get("portfolio", {})
        prompt = f"""Assess risk for a potential {ticker} trade.

Portfolio Status:
- Total value: ${portfolio.get('total_value', 0):,.2f}
- Daily P&L: ${portfolio.get('daily_pnl', 0):,.2f} ({portfolio.get('daily_pnl_pct', 0):.2%})
- Open positions: {portfolio.get('open_positions', 0)}
- Exposure ratio: {portfolio.get('exposure_ratio', 0):.1%} of portfolio deployed
- Largest single position: {portfolio.get('largest_position_pct', 0):.1%} of portfolio
- Max daily drawdown limit: {MAX_DAILY_DRAWDOWN:.0%}

Submit your risk-based vote for {ticker}."""

        return self._call_claude(prompt)

    def _check_max_drawdown(self) -> bool:
        """Returns True if today's realized P&L has breached the 2% hard-stop."""
        try:
            daily_pnl = self.state.get_daily_pnl(for_date=date.today())
            open_positions = self.state.get_open_positions()
            if not open_positions:
                return False
            # Use first open position's entry as rough portfolio proxy
            # Stage 4 will wire in real portfolio value from Alpaca
            portfolio_proxy = sum(
                p["entry_price"] * p["quantity"] for p in open_positions
            )
            if portfolio_proxy <= 0:
                return False
            return (daily_pnl / portfolio_proxy) <= -MAX_DAILY_DRAWDOWN
        except Exception as exc:
            logger.error("RiskAgent drawdown check failed: %s", exc)
            return False
