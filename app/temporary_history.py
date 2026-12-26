"""SQLite-backed short-lived checkpoint for live scanner state.

The database lives on the runner's temporary filesystem. Market snapshots and
candles expire after one hour by default; alert cooldowns are retained longer
so a process restart does not immediately duplicate a Telegram alert.
"""
import json
import os
import sqlite3
import time
from collections import deque
from pathlib import Path

from app.memory_history import MemoryHistoryStore


class TemporaryHistoryStore(MemoryHistoryStore):
    def __init__(self, db_path=None, retention_seconds=None, alert_retention_seconds=21600):
        super().__init__(snapshot_limit=1000)
        self.retention_ms = max(60, int(
            retention_seconds if retention_seconds is not None
            else os.getenv("HISTORY_RETENTION_SECONDS", "46800")
        )) * 1000
        self.alert_retention_ms = max(60, int(alert_retention_seconds)) * 1000
        self.db_path = db_path or os.getenv(
            "HISTORY_DB_PATH", "/tmp/xaut-direction/history.sqlite3"
        )
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.db_path, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS snapshots (
                symbol TEXT NOT NULL, timestamp_ms INTEGER NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(symbol, timestamp_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_snapshots_time ON snapshots(timestamp_ms);
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL, resolution TEXT NOT NULL, candle_time INTEGER NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY(symbol, resolution, candle_time)
            );
            CREATE INDEX IF NOT EXISTS idx_candles_time ON candles(candle_time);
            CREATE TABLE IF NOT EXISTS alert_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp_ms INTEGER NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_alert_records_time ON alert_records(timestamp_ms);
            CREATE TABLE IF NOT EXISTS alerts (
                symbol TEXT NOT NULL, direction TEXT NOT NULL, timestamp_ms INTEGER NOT NULL,
                PRIMARY KEY(symbol, direction)
            );
        """)
        self._db.commit()
        self._restore()
        self.prune_expired()

    def _restore(self):
        cutoff = int(time.time() * 1000) - self.retention_ms
        for symbol, stamp, payload in self._db.execute(
            "SELECT symbol, timestamp_ms, payload FROM snapshots "
            "WHERE timestamp_ms >= ? ORDER BY timestamp_ms", (cutoff,)
        ):
            row = json.loads(payload)
            self._snapshots[symbol].append(row)
        for symbol, resolution, candle_time, payload in self._db.execute(
            "SELECT symbol, resolution, candle_time, payload FROM candles "
            "WHERE candle_time >= ? ORDER BY candle_time", (cutoff,)
        ):
            limit = int(self.candle_limits.get(resolution, 500))
            key = (symbol, resolution)
            if key not in self._candles:
                self._candles[key] = __import__("collections").deque(maxlen=limit)
            self._candles[key].append(json.loads(payload))
        for (payload,) in self._db.execute(
            "SELECT payload FROM (SELECT timestamp_ms, payload FROM alert_records ORDER BY timestamp_ms DESC LIMIT 50) ORDER BY timestamp_ms ASC"
        ):
            self._recent_alerts.append(json.loads(payload))
        alert_cutoff = int(time.time() * 1000) - self.alert_retention_ms
        self._alerts.update({
            (symbol, direction): int(stamp)
            for symbol, direction, stamp in self._db.execute(
                "SELECT symbol, direction, timestamp_ms FROM alerts WHERE timestamp_ms >= ?",
                (alert_cutoff,)
            )
        })

    def save(self, snapshot):
        super().save(snapshot)
        row = {
            "timestamp_ms": int(snapshot.timestamp_ms),
            "price": snapshot.price,
            "open_interest": snapshot.open_interest,
            "funding_rate": snapshot.funding_rate,
        }
        self._db.execute(
            "INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
            (snapshot.symbol, row["timestamp_ms"], json.dumps(row, separators=(",", ":")))
        )
        candle_rows = []
        for candle in snapshot.candles:
            try:
                resolution = str(candle["resolution"])
                stamp = int(candle["time"])
                if stamp < int(snapshot.timestamp_ms) - self.retention_ms:
                    continue
                payload = {**candle, "time": stamp, "resolution": resolution}
                candle_rows.append((
                    snapshot.symbol, resolution, stamp,
                    json.dumps(payload, separators=(",", ":"))
                ))
            except (KeyError, TypeError, ValueError):
                continue
        self._db.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?, ?, ?, ?)", candle_rows
        )
        self._db.commit()

    def record_alert_sent(self, symbol, direction, timestamp_ms):
        super().record_alert_sent(symbol, direction, timestamp_ms)
        self._db.execute(
            "INSERT OR REPLACE INTO alerts VALUES (?, ?, ?)",
            (str(symbol), str(direction), int(timestamp_ms))
        )
        self._db.commit()

    def save_alert_record(self, record):
        super().save_alert_record(record)
        self._db.execute(
            "INSERT INTO alert_records(timestamp_ms, payload) VALUES (?, ?)",
            (int(record.get("timestamp_ms", 0)), json.dumps(record, separators=(",", ":")))
        )
        self._db.execute(
            "DELETE FROM alert_records WHERE id NOT IN "
            "(SELECT id FROM alert_records ORDER BY timestamp_ms DESC LIMIT 50)"
        )
        self._db.commit()

    def prune_expired(self, now_ms=None):
        now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        cutoff = now_ms - self.retention_ms
        alert_cutoff = now_ms - self.alert_retention_ms
        self._db.execute("DELETE FROM snapshots WHERE timestamp_ms < ?", (cutoff,))
        self._db.execute("DELETE FROM candles WHERE candle_time < ?", (cutoff,))
        self._db.execute("DELETE FROM alerts WHERE timestamp_ms < ?", (alert_cutoff,))
        self._db.execute("DELETE FROM alert_records WHERE timestamp_ms < ?", (alert_cutoff,))
        self._db.commit()
        for symbol, rows in list(self._snapshots.items()):
            self._snapshots[symbol] = type(rows)(
                (x for x in rows if x["timestamp_ms"] >= cutoff),
                maxlen=self.snapshot_limit
            )
        for key, rows in list(self._candles.items()):
            limit = rows.maxlen
            self._candles[key] = type(rows)(
                (x for x in rows if int(x.get("time", 0)) >= cutoff),
                maxlen=limit
            )
        self._recent_alerts = deque(
            (x for x in self._recent_alerts if int(x.get("timestamp_ms", 0)) >= alert_cutoff),
            maxlen=50
        )
        self._alerts = {
            key: stamp for key, stamp in self._alerts.items() if stamp >= alert_cutoff
        }

    def close(self):
        if getattr(self, "_db", None) is not None:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._db.close()
            self._db = None
