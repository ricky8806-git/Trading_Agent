import json
import sqlite3
from datetime import datetime, date
from pathlib import Path
from typing import Optional


DB_PATH = Path(__file__).parent.parent / "data" / "alpha_committee.db"

AGENT_NAMES = ["TechnicalsAgent", "MacroAgent", "RiskAgent", "SentimentAgent"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS committee_weights (
    agent_name      TEXT PRIMARY KEY,
    weight          REAL    NOT NULL DEFAULT 1.0,
    win_rate        REAL    NOT NULL DEFAULT 0.0,
    total_votes     INTEGER NOT NULL DEFAULT 0,
    correct_votes   INTEGER NOT NULL DEFAULT 0,
    updated_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS trade_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker          TEXT        NOT NULL,
    action          TEXT        NOT NULL,
    quantity        REAL        NOT NULL,
    entry_price     REAL        NOT NULL,
    exit_price      REAL,
    entry_time      TIMESTAMP   NOT NULL,
    exit_time       TIMESTAMP,
    pnl             REAL,
    sp500_return    REAL,
    agents_voted    TEXT,
    market_snapshot TEXT,
    status          TEXT        NOT NULL DEFAULT 'OPEN'
);

CREATE TABLE IF NOT EXISTS daily_retros (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    date                DATE        NOT NULL UNIQUE,
    total_pnl           REAL        NOT NULL DEFAULT 0.0,
    sp500_pnl           REAL        NOT NULL DEFAULT 0.0,
    alpha               REAL        NOT NULL DEFAULT 0.0,
    num_trades          INTEGER     NOT NULL DEFAULT 0,
    win_rate            REAL        NOT NULL DEFAULT 0.0,
    max_drawdown        REAL        NOT NULL DEFAULT 0.0,
    agent_performance   TEXT,
    notes               TEXT
);
"""


class StateManager:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            for name in AGENT_NAMES:
                conn.execute(
                    "INSERT OR IGNORE INTO committee_weights (agent_name) VALUES (?)",
                    (name,),
                )
            try:
                conn.execute("ALTER TABLE trade_logs ADD COLUMN market_snapshot TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists

    # --- Agent weights ---

    def get_agent_weight(self, agent_name: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT weight FROM committee_weights WHERE agent_name = ?",
                (agent_name,),
            ).fetchone()
        return row["weight"] if row else 1.0

    def update_agent_vote_result(self, agent_name: str, was_correct: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE committee_weights
                SET total_votes   = total_votes + 1,
                    correct_votes = correct_votes + ?,
                    win_rate      = CAST(correct_votes + ? AS REAL) / (total_votes + 1),
                    updated_at    = CURRENT_TIMESTAMP
                WHERE agent_name = ?
                """,
                (1 if was_correct else 0, 1 if was_correct else 0, agent_name),
            )

    # --- Trade logs ---

    def log_trade(
        self,
        ticker: str,
        action: str,
        quantity: float,
        entry_price: float,
        agents_voted: list[dict],
        entry_time: Optional[datetime] = None,
        market_snapshot: Optional[dict] = None,
    ) -> int:
        entry_time = entry_time or datetime.utcnow()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO trade_logs
                    (ticker, action, quantity, entry_price, entry_time,
                     agents_voted, market_snapshot, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (
                    ticker,
                    action,
                    quantity,
                    entry_price,
                    entry_time.isoformat(),
                    json.dumps(agents_voted),
                    json.dumps(market_snapshot) if market_snapshot else None,
                ),
            )
            return cursor.lastrowid

    def close_trade(
        self,
        trade_id: int,
        exit_price: float,
        sp500_return: float,
        exit_time: Optional[datetime] = None,
    ) -> None:
        exit_time = exit_time or datetime.utcnow()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT entry_price, quantity, action FROM trade_logs WHERE id = ?",
                (trade_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Trade {trade_id} not found")
            direction = 1 if row["action"] == "BUY" else -1
            pnl = (exit_price - row["entry_price"]) * row["quantity"] * direction
            conn.execute(
                """
                UPDATE trade_logs
                SET exit_price  = ?,
                    exit_time   = ?,
                    pnl         = ?,
                    sp500_return = ?,
                    status      = 'CLOSED'
                WHERE id = ?
                """,
                (exit_price, exit_time.isoformat(), pnl, sp500_return, trade_id),
            )

    def get_open_positions(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trade_logs WHERE status = 'OPEN'"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_daily_pnl(self, for_date: Optional[date] = None) -> float:
        for_date = for_date or date.today()
        date_str = for_date.isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(pnl), 0.0) AS daily_pnl
                FROM trade_logs
                WHERE DATE(exit_time) = ? AND status = 'CLOSED'
                """,
                (date_str,),
            ).fetchone()
        return row["daily_pnl"] if row else 0.0

    # --- Daily retros ---

    def save_daily_retro(
        self,
        retro_date: date,
        total_pnl: float,
        sp500_pnl: float,
        num_trades: int,
        win_rate: float,
        max_drawdown: float,
        agent_performance: dict,
        notes: str = "",
    ) -> None:
        alpha = total_pnl - sp500_pnl
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_retros
                    (date, total_pnl, sp500_pnl, alpha, num_trades, win_rate,
                     max_drawdown, agent_performance, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    total_pnl         = excluded.total_pnl,
                    sp500_pnl         = excluded.sp500_pnl,
                    alpha             = excluded.alpha,
                    num_trades        = excluded.num_trades,
                    win_rate          = excluded.win_rate,
                    max_drawdown      = excluded.max_drawdown,
                    agent_performance = excluded.agent_performance,
                    notes             = excluded.notes
                """,
                (
                    retro_date.isoformat(),
                    total_pnl,
                    sp500_pnl,
                    alpha,
                    num_trades,
                    win_rate,
                    max_drawdown,
                    json.dumps(agent_performance),
                    notes,
                ),
            )

    def get_retros(self, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_retros ORDER BY date DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
