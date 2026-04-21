from typing import Any

from ..base_agent import BaseAgent, Vote

_ROLE_PROMPT = """You are the Sentiment Agent on The Alpha Committee — a news and social sentiment analyst
who reads market narratives before the committee votes.

Your job is to assess recent news headlines to vote BUY, SELL, or HOLD.

Rules:
- Vote BUY when sentiment is clearly positive: strong earnings beat, analyst upgrade,
  positive product news, or bullish macro narrative.
- Vote SELL on negative catalysts: earnings miss, analyst downgrade, regulatory risk,
  or clearly negative news flow.
- Vote HOLD when sentiment is neutral, mixed, sparse, or no fresh headlines exist.
- In your reasoning, always include a Sentiment Score in this exact format: "Sentiment Score: X.XX"
  where X.XX is a number between -1.0 (very bearish) and 1.0 (very bullish).
- Confidence reflects recency and clarity: 0.3 for sparse data, 0.8+ for clear recent catalysts.
- Reason in 2-3 sentences maximum.
"""


class SentimentAgent(BaseAgent):
    def __init__(self, client, state, model="claude-opus-4-7"):
        super().__init__(
            name="SentimentAgent",
            role_prompt=_ROLE_PROMPT,
            client=client,
            state=state,
            model=model,
        )

    def analyze(self, ticker: str, market_data: dict[str, Any]) -> Vote:
        sentiment = market_data.get("sentiment", {})
        headlines = sentiment.get("headlines", [])

        prompt = f"""Assess news sentiment for a potential {ticker} trade.

Recent Headlines ({len(headlines)} found):
{self._format_headlines(headlines)}

Analyze these headlines and vote BUY, SELL, or HOLD.
Your reasoning MUST include a Sentiment Score between -1.0 and 1.0 in this format:
"Sentiment Score: X.XX"

Submit your sentiment-based vote for {ticker}."""

        return self._call_claude(prompt)

    def _format_headlines(self, headlines: list[str]) -> str:
        if not headlines:
            return "  (No recent headlines found — defaulting to HOLD with low confidence.)"
        return "\n".join(f"  - {h}" for h in headlines[:10])
