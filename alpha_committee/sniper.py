import logging
from datetime import datetime
from typing import Any

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler

from .broker import PaperBroker
from .committee import AlphaCommittee
from .state import StateManager

logger = logging.getLogger(__name__)

MARKET_OPEN = (9, 30)   # ET hour, minute
MARKET_CLOSE = (16, 0)
ET = pytz.timezone("America/New_York")

RSI_ENTRY_MAX = 40.0    # Only enter if RSI < 40


class Sniper:
    def __init__(
        self,
        committee: AlphaCommittee,
        broker: PaperBroker,
        state: StateManager,
        watchlist: list[str],
        config: dict[str, Any],
    ):
        self.committee = committee
        self.broker = broker
        self.state = state
        self.watchlist = watchlist
        self.config = config
        self.scheduler = BlockingScheduler(timezone=ET)

    def start(self) -> None:
        # Fire every 30 minutes, Mon-Fri, during market hours
        self.scheduler.add_job(
            func=self._scan_cycle,
            trigger="cron",
            day_of_week="mon-fri",
            hour="9-15",
            minute="0,30",
            id="sniper_30min",
            name="30-min Sniper Scan",
            misfire_grace_time=60,
        )
        logger.info("Sniper scheduler started — watching %d tickers", len(self.watchlist))
        self.scheduler.start()

    def _scan_cycle(self) -> None:
        now_et = datetime.now(ET)
        if not self._is_market_open(now_et):
            logger.debug("Market closed at %s — skipping scan", now_et.strftime("%H:%M ET"))
            return

        logger.info("=== Sniper scan at %s ===", now_et.strftime("%H:%M ET"))
        portfolio_value = self.broker.get_portfolio_value()
        open_positions = self.broker.get_positions()
        daily_pnl = self.state.get_daily_pnl()

        for ticker in self.watchlist:
            try:
                self._evaluate_ticker(ticker, portfolio_value, open_positions, daily_pnl)
            except Exception as exc:
                logger.error("Error evaluating %s: %s", ticker, exc)

    def _evaluate_ticker(
        self,
        ticker: str,
        portfolio_value: float,
        open_positions: list[dict],
        daily_pnl: float,
    ) -> None:
        bars = self.broker.get_bars(ticker, limit=210)
        if not bars:
            logger.warning("No bars for %s — skipping", ticker)
            return

        indicators = self._compute_indicators(bars)
        yf_data = self._fetch_yfinance_data(ticker)
        macro_context = self._build_macro_context(yf_data)

        market_data = {
            "bars": bars[-20:],
            "indicators": indicators,
            "macro": macro_context,
            "portfolio": {
                "total_value": portfolio_value,
                "daily_pnl": daily_pnl,
                "daily_pnl_pct": daily_pnl / portfolio_value if portfolio_value else 0,
                "open_positions": len(open_positions),
                "exposure_ratio": sum(p["market_value"] for p in open_positions) / portfolio_value
                if portfolio_value else 0,
                "largest_position_pct": max(
                    (p["market_value"] / portfolio_value for p in open_positions), default=0
                ) if portfolio_value else 0,
            },
            "sentiment": {
                "headlines": yf_data["headlines"],
            },
        }

        decision = self.committee.deliberate(ticker, market_data)

        if decision.action == "BUY" and decision.consensus_reached:
            self._attempt_entry(ticker, decision, indicators, market_data, portfolio_value)
        elif decision.action == "SELL":
            self._attempt_exit(ticker, decision, open_positions)

    def _attempt_entry(
        self,
        ticker: str,
        decision: Any,
        indicators: dict[str, Any],
        market_data: dict[str, Any],
        portfolio_value: float,
    ) -> None:
        rsi = indicators.get("rsi")
        vwap = indicators.get("vwap")
        last_close = indicators.get("last_close")

        # Sniper filter: RSI < threshold AND price crossed above VWAP
        rsi_ok = rsi is not None and rsi < RSI_ENTRY_MAX
        vwap_ok = vwap is not None and last_close is not None and last_close > vwap

        if not (rsi_ok and vwap_ok):
            logger.info(
                "%s BUY consensus but sniper filter blocked (RSI=%.1f, close=%.2f, VWAP=%.2f)",
                ticker,
                rsi or -1,
                last_close or -1,
                vwap or -1,
            )
            return

        qty = max(1, int((portfolio_value * 0.05) / (last_close or 1)))
        result = self.broker.submit_order(ticker, qty, "BUY")
        if result:
            self.state.log_trade(
                ticker=ticker,
                action="BUY",
                quantity=qty,
                entry_price=last_close,
                agents_voted=[v.to_dict() for v in decision.votes],
                market_snapshot=market_data["indicators"],
            )
            logger.info("ENTERED %s x%d @ %.2f (RSI=%.1f, VWAP=%.2f)", ticker, qty, last_close, rsi, vwap)

    def _attempt_exit(self, ticker: str, decision: Any, open_positions: list[dict]) -> None:
        position = next((p for p in open_positions if p["ticker"] == ticker), None)
        if not position:
            return
        result = self.broker.submit_order(ticker, position["qty"], "SELL")
        if result:
            logger.info("EXITED %s x%d", ticker, position["qty"])

    def _compute_indicators(self, bars: list[dict]) -> dict[str, Any]:
        if len(bars) < 2:
            return {}
        try:
            import pandas as pd

            df = pd.DataFrame(bars)
            for col in ("c", "h", "l", "v"):
                df[col] = df[col].astype(float)

            closes = df["c"]

            # RSI(14) via Wilder smoothing
            delta = closes.diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            rs = gain / loss.replace(0, float("nan"))
            rsi_val = (100 - 100 / (1 + rs)).iloc[-1]

            df["tp"] = (df["h"] + df["l"] + df["c"]) / 3
            vwap = (df["tp"] * df["v"]).sum() / df["v"].sum()

            def _ema(length: int):
                if len(closes) < length:
                    return None
                val = closes.ewm(span=length, adjust=False).mean().iloc[-1]
                return round(float(val), 4) if not pd.isna(val) else None

            vol_ratio = df["v"].iloc[-1] / df["v"].mean() if df["v"].mean() > 0 else None

            return {
                "rsi": round(float(rsi_val), 2) if not pd.isna(rsi_val) else None,
                "vwap": round(float(vwap), 4),
                "ema20": _ema(20),
                "ema50": _ema(50),
                "ema200": _ema(200),
                "volume_ratio": round(float(vol_ratio), 2) if vol_ratio is not None else None,
                "last_close": round(float(closes.iloc[-1]), 4),
            }
        except Exception as exc:
            logger.error("Indicator computation failed: %s", exc)
            return {"last_close": float(bars[-1]["c"]) if bars else None}

    def _fetch_yfinance_data(self, ticker: str) -> dict[str, Any]:
        import time
        import yfinance as yf

        empty: dict[str, Any] = {
            "headlines": [],
            "pe_ratio": None,
            "revenue_growth": None,
            "debt_to_equity": None,
        }
        for attempt in range(3):
            try:
                yf_ticker = yf.Ticker(ticker)
                info = yf_ticker.info or {}
                news = yf_ticker.news or []

                headlines = []
                for item in news[:10]:
                    title = (
                        item.get("content", {}).get("title")
                        or item.get("title")
                        or ""
                    )
                    if title:
                        headlines.append(title)

                pe = info.get("trailingPE") or info.get("forwardPE")
                rev_growth = info.get("revenueGrowth")
                de = info.get("debtToEquity")

                return {
                    "headlines": headlines,
                    "pe_ratio": round(float(pe), 2) if pe else None,
                    "revenue_growth": round(float(rev_growth), 4) if rev_growth is not None else None,
                    "debt_to_equity": round(float(de), 2) if de is not None else None,
                }
            except Exception as exc:
                if attempt < 2:
                    time.sleep(2)
                    logger.warning("yfinance retry %d for %s: %s", attempt + 1, ticker, exc)
                else:
                    logger.error("yfinance failed for %s after 3 attempts: %s", ticker, exc)
                    return empty
        return empty

    def _build_macro_context(self, yf_data: dict[str, Any]) -> dict[str, Any]:
        return {
            "spy_price": None,
            "spy_vs_sma50": None,
            "vix": None,
            "regime": "unknown",
            "sector": "unknown",
            "sector_trend": None,
            "risk_events": "None known",
            "pe_ratio": yf_data.get("pe_ratio"),
            "revenue_growth": yf_data.get("revenue_growth"),
            "debt_to_equity": yf_data.get("debt_to_equity"),
        }

    def _is_market_open(self, now_et: datetime) -> bool:
        open_minutes = MARKET_OPEN[0] * 60 + MARKET_OPEN[1]
        close_minutes = MARKET_CLOSE[0] * 60 + MARKET_CLOSE[1]
        current_minutes = now_et.hour * 60 + now_et.minute
        return open_minutes <= current_minutes < close_minutes
