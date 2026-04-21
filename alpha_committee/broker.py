import logging
from typing import Any

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)


class PaperBroker:
    def __init__(self, api_key: str, secret_key: str, base_url: str):
        paper = "paper-api" in base_url
        self.trading = TradingClient(api_key, secret_key, paper=paper)
        self.data = StockHistoricalDataClient(api_key, secret_key)

    # --- Market data ---

    def get_bars(
        self,
        ticker: str,
        timeframe: TimeFrame = TimeFrame.Minute,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        from datetime import datetime, timedelta
        import pytz

        end = datetime.now(pytz.UTC)
        start = end - timedelta(hours=limit * 2)

        try:
            request = StockBarsRequest(
                symbol_or_symbols=ticker,
                timeframe=timeframe,
                start=start,
                end=end,
                limit=limit,
            )
            bars_response = self.data.get_stock_bars(request)
            bars = bars_response[ticker] if ticker in bars_response else []
            return [
                {
                    "t": str(b.timestamp),
                    "o": float(b.open),
                    "h": float(b.high),
                    "l": float(b.low),
                    "c": float(b.close),
                    "v": int(b.volume),
                }
                for b in bars
            ]
        except Exception as exc:
            logger.error("get_bars failed for %s: %s", ticker, exc)
            return []

    # --- Order execution ---

    def submit_order(self, ticker: str, qty: float, side: str) -> dict[str, Any] | None:
        order_side = OrderSide.BUY if side.upper() == "BUY" else OrderSide.SELL
        try:
            request = MarketOrderRequest(
                symbol=ticker,
                qty=qty,
                side=order_side,
                time_in_force=TimeInForce.DAY,
            )
            order = self.trading.submit_order(request)
            logger.info("Order submitted: %s %s x%s → id=%s", side, ticker, qty, order.id)
            return {
                "id": str(order.id),
                "ticker": ticker,
                "side": side,
                "qty": qty,
                "status": str(order.status),
            }
        except Exception as exc:
            logger.error("submit_order failed for %s %s: %s", side, ticker, exc)
            return None

    # --- Portfolio ---

    def get_portfolio_value(self) -> float:
        try:
            account = self.trading.get_account()
            return float(account.portfolio_value)
        except Exception as exc:
            logger.error("get_portfolio_value failed: %s", exc)
            return 0.0

    def get_positions(self) -> list[dict[str, Any]]:
        try:
            positions = self.trading.get_all_positions()
            return [
                {
                    "ticker": p.symbol,
                    "qty": float(p.qty),
                    "market_value": float(p.market_value),
                    "unrealized_pl": float(p.unrealized_pl),
                    "current_price": float(p.current_price),
                }
                for p in positions
            ]
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []
