import logging
import sys
from pathlib import Path

import anthropic
import yaml

from alpha_committee.broker import PaperBroker
from alpha_committee.committee import AlphaCommittee
from alpha_committee.sniper import Sniper
from alpha_committee.state import StateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("alpha_committee.log"),
    ],
)
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found. Copy config.yaml and fill in your API keys."
        )
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    logger.info("The Alpha Committee — starting up")

    config = load_config()

    state = StateManager()
    logger.info("StateManager initialized — DB ready")

    broker = PaperBroker(
        api_key=config["alpaca"]["api_key"],
        secret_key=config["alpaca"]["secret_key"],
        base_url=config["alpaca"]["base_url"],
    )
    logger.info("PaperBroker connected to Alpaca")

    client = anthropic.Anthropic(api_key=config["anthropic"]["api_key"])
    model = config["anthropic"].get("model", "claude-opus-4-7")

    committee = AlphaCommittee(client=client, state=state, model=model)
    logger.info("AlphaCommittee assembled — 4 agents ready")

    watchlist: list[str] = config.get("watchlist", ["SPY"])
    logger.info("Watchlist: %s", watchlist)

    sniper = Sniper(
        committee=committee,
        broker=broker,
        state=state,
        watchlist=watchlist,
        config=config,
    )

    logger.info("Sniper armed — 30-min polling loop starting (market hours only)")
    sniper.start()  # blocking


if __name__ == "__main__":
    main()
