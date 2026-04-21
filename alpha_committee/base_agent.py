import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import anthropic

from .state import StateManager

logger = logging.getLogger(__name__)


@dataclass
class Vote:
    agent_name: str
    ticker: str
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: float  # 0.0 – 1.0
    reasoning: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "ticker": self.ticker,
            "action": self.action,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "timestamp": self.timestamp.isoformat(),
        }


_VOTE_SCHEMA = {
    "name": "submit_vote",
    "description": "Submit a trading vote for a ticker.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["BUY", "SELL", "HOLD"],
                "description": "Trading recommendation",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Conviction level from 0.0 (no conviction) to 1.0 (maximum conviction)",
            },
            "reasoning": {
                "type": "string",
                "description": "Concise explanation (2-3 sentences) supporting this vote",
            },
        },
        "required": ["action", "confidence", "reasoning"],
    },
}


class BaseAgent(ABC):
    def __init__(
        self,
        name: str,
        role_prompt: str,
        client: anthropic.Anthropic,
        state: StateManager,
        model: str = "claude-opus-4-7",
    ):
        self.name = name
        self.role_prompt = role_prompt
        self.client = client
        self.state = state
        self.model = model

    @abstractmethod
    def analyze(self, ticker: str, market_data: dict[str, Any]) -> Vote:
        """Analyze market data for a ticker and return a Vote.

        Must never raise — return a HOLD with low confidence on any error.
        """

    def _call_claude(self, user_prompt: str) -> Vote:
        """Call Claude with the agent's role prompt and return a parsed Vote."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=self.role_prompt,
                tools=[_VOTE_SCHEMA],
                tool_choice={"type": "any"},
                messages=[{"role": "user", "content": user_prompt}],
            )
            for block in response.content:
                if block.type == "tool_use" and block.name == "submit_vote":
                    inp = block.input
                    return Vote(
                        agent_name=self.name,
                        ticker=self._extract_ticker(user_prompt),
                        action=inp["action"],
                        confidence=float(inp["confidence"]),
                        reasoning=inp["reasoning"],
                    )
            logger.warning("%s: no tool_use block in response — defaulting to HOLD", self.name)
        except Exception as exc:
            logger.error("%s: Claude call failed — %s", self.name, exc)

        return self._safe_hold(self._extract_ticker(user_prompt))

    def _safe_hold(self, ticker: str) -> Vote:
        return Vote(
            agent_name=self.name,
            ticker=ticker,
            action="HOLD",
            confidence=0.0,
            reasoning="Agent failed to produce a valid vote.",
        )

    def _extract_ticker(self, prompt: str) -> str:
        """Best-effort ticker extraction from the prompt string."""
        for word in prompt.split():
            if word.isupper() and 1 <= len(word) <= 5:
                return word
        return "UNKNOWN"

    def get_weight(self) -> float:
        return self.state.get_agent_weight(self.name)
