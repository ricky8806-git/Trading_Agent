import logging
from dataclasses import dataclass, field
from typing import Any

import anthropic

from .agents import MacroAgent, RiskAgent, SentimentAgent, TechnicalsAgent
from .base_agent import Vote
from .state import StateManager

logger = logging.getLogger(__name__)


@dataclass
class CommitteeDecision:
    ticker: str
    action: str  # BUY | SELL | HOLD
    weighted_confidence: float
    votes: list[Vote]
    reasoning_summary: str
    consensus_reached: bool

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "action": self.action,
            "weighted_confidence": self.weighted_confidence,
            "votes": [v.to_dict() for v in self.votes],
            "reasoning_summary": self.reasoning_summary,
            "consensus_reached": self.consensus_reached,
        }


class AlphaCommittee:
    # Minimum fraction of agents that must agree on an action (3 of 4)
    MIN_AGREEMENT = 3
    MIN_CONFIDENCE = 0.6

    def __init__(self, client: anthropic.Anthropic, state: StateManager, model: str = "claude-opus-4-7"):
        self.state = state
        self.agents = [
            TechnicalsAgent(client, state, model),
            MacroAgent(client, state, model),
            RiskAgent(client, state, model),
            SentimentAgent(client, state, model),
        ]

    def deliberate(self, ticker: str, market_data: dict[str, Any]) -> CommitteeDecision:
        votes: list[Vote] = []
        for agent in self.agents:
            try:
                vote = agent.analyze(ticker, market_data)
                votes.append(vote)
                logger.info(
                    "%s voted %s (confidence=%.2f) on %s",
                    agent.name, vote.action, vote.confidence, ticker,
                )
            except Exception as exc:
                logger.error("%s raised unexpectedly: %s", agent.name, exc)
                votes.append(agent._safe_hold(ticker))

        return self._aggregate(ticker, votes)

    def _aggregate(self, ticker: str, votes: list[Vote]) -> CommitteeDecision:
        # RiskAgent veto: if RiskAgent votes HOLD with confidence 1.0, block everything
        for vote in votes:
            if vote.agent_name == "RiskAgent" and vote.action == "HOLD" and vote.confidence == 1.0:
                logger.warning("RiskAgent veto applied for %s", ticker)
                return CommitteeDecision(
                    ticker=ticker,
                    action="HOLD",
                    weighted_confidence=1.0,
                    votes=votes,
                    reasoning_summary=f"RiskAgent veto: {vote.reasoning}",
                    consensus_reached=False,
                )

        # Tally weighted votes per action
        action_scores: dict[str, float] = {"BUY": 0.0, "SELL": 0.0, "HOLD": 0.0}
        action_counts: dict[str, int] = {"BUY": 0, "SELL": 0, "HOLD": 0}
        total_weight = 0.0

        for vote in votes:
            weight = self.state.get_agent_weight(vote.agent_name)
            action_scores[vote.action] += vote.confidence * weight
            action_counts[vote.action] += 1
            total_weight += weight

        best_action = max(action_scores, key=action_scores.__getitem__)
        weighted_conf = action_scores[best_action] / total_weight if total_weight > 0 else 0.0
        agreement_count = action_counts[best_action]

        consensus = (
            agreement_count >= self.MIN_AGREEMENT
            and weighted_conf >= self.MIN_CONFIDENCE
            and best_action != "HOLD"
        )

        if not consensus:
            best_action = "HOLD"

        reasoning_parts = [
            f"{v.agent_name}: {v.action} ({v.confidence:.2f}) — {v.reasoning}"
            for v in votes
        ]
        summary = " | ".join(reasoning_parts)

        logger.info(
            "Committee decision for %s: %s (conf=%.2f, agreement=%d/4, consensus=%s)",
            ticker, best_action, weighted_conf, agreement_count, consensus,
        )

        return CommitteeDecision(
            ticker=ticker,
            action=best_action,
            weighted_confidence=weighted_conf,
            votes=votes,
            reasoning_summary=summary,
            consensus_reached=consensus,
        )
