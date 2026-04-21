# The Alpha Committee

A multi-agent AI investment system designed to beat the S&P 500 over 6 months.
Four specialized Claude analyst agents deliberate on trades every 30 minutes.

## Roadmap

| Stage | Focus | Key Components |
|-------|-------|----------------|
| 1 | Infrastructure | Agent State, 30-min Sniper loop, Alpaca Paper Mock |
| 2 | Intelligence | Fundamental & Sentiment Scrapers for 2026 Alpha |
| 3 | Learning Loop | Daily Retro engine & Evolutionary agent weights |
| 4 | Command Center | Live Alpaca trading & Streamlit Dashboard |

## Tech Stack

- **LLM**: Claude (Anthropic API) — `claude-opus-4-7` by default
- **Market data + execution**: Alpaca paper/live trading API (`alpaca-py`)
- **State persistence**: SQLite via `data/alpha_committee.db`
- **Scheduler**: APScheduler (30-min polling, market hours only)
- **Config**: `config.yaml` (gitignored — never commit API keys)

## Project Structure

```
alpha_committee/
├── state.py          # SQLite StateManager (committee_weights, trade_logs, daily_retros)
├── base_agent.py     # Vote dataclass + BaseAgent ABC
├── committee.py      # AlphaCommittee orchestrator (weighted vote aggregation)
├── sniper.py         # 30-min APScheduler loop + RSI/VWAP entry filter
├── broker.py         # PaperBroker wrapping alpaca-py SDK
└── agents/
    ├── technicals.py # Price action, RSI, VWAP, moving averages
    ├── macro.py      # Sector rotation, market regime, VIX context
    ├── risk.py       # Drawdown guard (2% max daily loss hard-stop)
    └── sentiment.py  # News/social sentiment (scrapers wired in Stage 2)
```

## Key Design Decisions

- **Agent weights**: All agents start at weight 1.0. Stage 3 evolves weights based on win rate.
- **Consensus rule**: Weighted confidence avg > 0.6 AND ≥ 3/4 agents agree to trigger a trade.
- **Sniper filter**: Even with a BUY consensus, entry only fires if RSI < 40 AND VWAP crossover.
- **Risk veto**: RiskAgent hard-stops all new entries if daily portfolio drawdown ≥ 2%.
- **Single integration**: Alpaca handles both market data bars and order execution.

## Running the System

```bash
# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp config.yaml.example config.yaml
# Edit config.yaml with your Alpaca paper trading keys and Anthropic API key

# Start the committee
python main.py
```

## Configuration (`config.yaml`)

```yaml
alpaca:
  api_key: YOUR_ALPACA_KEY
  secret_key: YOUR_ALPACA_SECRET
  base_url: https://paper-api.alpaca.markets

anthropic:
  api_key: YOUR_ANTHROPIC_KEY
  model: claude-opus-4-7

watchlist:
  - AAPL
  - MSFT
  - NVDA
  - GOOGL
  - AMZN
  - SPY

thresholds:
  min_confidence: 0.6
  min_agent_agreement: 3
  max_daily_drawdown: 0.02
  rsi_entry_max: 40
```

## Conventions

- All dollar amounts are in USD floats
- Timestamps are UTC `datetime` objects
- Agent `analyze()` methods must always return a `Vote` — never raise
- Never commit `config.yaml`, `data/`, or `.env` files
