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
            CREATE TABLE IF NOT EXISTS flow_baseline (
                symbol TEXT NOT NULL, timestamp_ms INTEGER NOT NULL,
                notional_imbalance REAL, buy_sell_ratio REAL,
                PRIMARY KEY(symbol, timestamp_ms)
            );
            CREATE TABLE IF NOT EXISTS research_thresholds (
                id TEXT PRIMARY KEY, symbol TEXT NOT NULL, direction TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL, entry_price REAL NOT NULL,
                threshold_fingerprint TEXT NOT NULL, thresholds TEXT NOT NULL,
                payload TEXT NOT NULL, outcomes TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS daily_leaders (
                local_date TEXT NOT NULL, symbol TEXT NOT NULL, direction TEXT NOT NULL,
                daily_best_score REAL NOT NULL, daily_best_timestamp_ms INTEGER NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY(local_date, symbol, direction)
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


    def save_flow_baseline(self, symbol, timestamp_ms, notional_imbalance, buy_sell_ratio):
        self._db.execute(
            "INSERT OR REPLACE INTO flow_baseline VALUES (?, ?, ?, ?)",
            (str(symbol), int(timestamp_ms),
             float(notional_imbalance) if isinstance(notional_imbalance, (int, float)) else None,
             float(buy_sell_ratio) if isinstance(buy_sell_ratio, (int, float)) and buy_sell_ratio > 0 else None)
        )
        self._db.commit()

    def load_flow_baseline(self, symbol, limit=240):
        rows = self._db.execute(
            "SELECT timestamp_ms,notional_imbalance,buy_sell_ratio FROM flow_baseline "
            "WHERE symbol=? ORDER BY timestamp_ms DESC LIMIT ?", (str(symbol), max(0, int(limit)))
        ).fetchall()
        return [{"timestamp_ms": int(t), "notional_imbalance": n, "buy_sell_ratio": r}
                for t, n, r in reversed(rows)]

    def record_research_threshold(self, candidate, timestamp_ms, entry_price):
        """Create one immutable forward-outcome record for one successfully sent signal."""
        symbol = str(candidate.get("symbol") or "")
        direction = str(candidate.get("direction") or "")
        if (not symbol or direction not in ("up", "down")
                or not isinstance(entry_price, (int, float)) or entry_price <= 0):
            return None
        stamp = int(timestamp_ms)
        import hashlib
        pattern = candidate.get("research_pattern_gate") or {}
        thresholds = candidate.get("threshold_policy") or pattern.get("threshold_policy") or {}
        encoded = json.dumps(thresholds, sort_keys=True, separators=(",", ":"))
        fingerprint = hashlib.sha256(encoded.encode()).hexdigest()[:16]
        participation = pattern.get("participation") or {}
        flow = pattern.get("directional_flow") or {}
        triggered_indicators = list(participation.get("evidence") or [])
        selected_flow = flow.get("selected_metric")
        if selected_flow:
            triggered_indicators.append("taker_flow_" + str(selected_flow))
        if not triggered_indicators:
            triggered_indicators = ["combined_core_thresholds"]
        payload = {
            "research_families": candidate.get("research_families") or {},
            "indicator_readings": candidate.get("indicator_readings") or {},
            "ranking_score": candidate.get("ranking_score"),
            "triggered_indicators": sorted(set(triggered_indicators)),
            "threshold_contract": thresholds,
        }
        ident = hashlib.sha256(
            f"{symbol}|{direction}|{stamp}|{fingerprint}".encode()
        ).hexdigest()
        self._db.execute(
            "INSERT OR IGNORE INTO research_thresholds "
            "(id,symbol,direction,timestamp_ms,entry_price,threshold_fingerprint,thresholds,payload,outcomes) "
            "VALUES (?,?,?,?,?,?,?,?, '{}')",
            (ident, symbol, direction, stamp, float(entry_price), fingerprint, encoded,
             json.dumps(payload, separators=(",", ":"))))
        self._db.commit()
        return ident

    def update_research_outcomes(self, symbol, now_ms, current_price):
        """Measure each signal at +3h/+6h/+12h from the first price snapshot at/after target."""
        if not isinstance(current_price, (int, float)) or current_price <= 0:
            return []
        rows = self._db.execute(
            "SELECT id,direction,timestamp_ms,entry_price,outcomes FROM research_thresholds "
            "WHERE symbol=? AND timestamp_ms<=? ORDER BY timestamp_ms",
            (str(symbol), int(now_ms))).fetchall()
        matured = []
        horizons = (("3h", 3), ("6h", 6), ("12h", 12))
        for ident, direction, started, entry, raw in rows:
            outcomes = json.loads(raw or "{}")
            changed = False
            for label, hours in horizons:
                if label in outcomes:
                    continue
                target = int(started) + hours * 3600000
                if int(now_ms) < target:
                    continue
                future = self._db.execute(
                    "SELECT timestamp_ms,payload FROM snapshots WHERE symbol=? AND timestamp_ms>=? "
                    "AND timestamp_ms<=? ORDER BY timestamp_ms LIMIT 1",
                    (str(symbol), target, target + 300000)).fetchone()
                if not future:
                    if int(now_ms) > target + 300000:
                        outcomes[label] = {
                            "status": "unavailable_no_snapshot_within_5m",
                            "target_timestamp_ms": target,
                        }
                        matured.append({"symbol": str(symbol), "direction": direction,
                                        "horizon": label, "status": outcomes[label]["status"]})
                        changed = True
                    continue
                future_payload = json.loads(future[1])
                future_price = future_payload.get("price")
                if not isinstance(future_price, (int, float)) or future_price <= 0:
                    if int(now_ms) > target + 300000:
                        outcomes[label] = {
                            "status": "unavailable_invalid_future_price",
                            "target_timestamp_ms": target,
                        }
                        matured.append({"symbol": str(symbol), "direction": direction,
                                        "horizon": label, "status": outcomes[label]["status"]})
                        changed = True
                    continue
                outcome_ms = int(future[0])
                path_rows = self._db.execute(
                    "SELECT payload FROM snapshots WHERE symbol=? AND timestamp_ms>=? "
                    "AND timestamp_ms<=? ORDER BY timestamp_ms",
                    (str(symbol), int(started), outcome_ms)).fetchall()
                path_prices = [json.loads(row[0]).get("price") for row in path_rows]
                path_prices = [float(value) for value in path_prices
                               if isinstance(value, (int, float)) and value > 0]
                low = min(path_prices) if path_prices else None
                high = max(path_prices) if path_prices else None
                if direction == "up":
                    ret = float(future_price) / float(entry) - 1
                    mfe = (high / float(entry) - 1) if high is not None else None
                    mae = (low / float(entry) - 1) if low is not None else None
                else:
                    ret = float(entry) / float(future_price) - 1
                    mfe = (float(entry) / low - 1) if low is not None else None
                    mae = (float(entry) / high - 1) if high is not None else None
                outcomes[label] = {
                    "status": "measured",
                    "outcome_timestamp_ms": outcome_ms,
                    "outcome_price": float(future_price),
                    "mark_to_market_return": ret,
                    "max_favorable_excursion": mfe,
                    "max_adverse_excursion": mae,
                    "target_10pct_hit": bool(mfe is not None and mfe >= 0.10),
                    "return_type": "hypothetical_gross_mark_to_market_no_fees_or_execution",
                }
                matured.append({"symbol": str(symbol), "direction": direction,
                                "horizon": label, **outcomes[label]})
                changed = True
            if changed:
                self._db.execute(
                    "UPDATE research_thresholds SET outcomes=? WHERE id=?",
                    (json.dumps(outcomes, separators=(",", ":")), ident))
        if matured:
            self._db.commit()
        return matured

    def threshold_outcome_summary(self):
        rows = self._db.execute(
            "SELECT symbol,direction,threshold_fingerprint,thresholds,payload,outcomes "
            "FROM research_thresholds ORDER BY timestamp_ms"
        ).fetchall()
        groups = {}
        for symbol, direction, fingerprint, thresholds, raw_payload, raw_outcomes in rows:
            payload = json.loads(raw_payload or "{}")
            indicators = payload.get("triggered_indicators") or ["combined_core_thresholds"]
            outcomes = json.loads(raw_outcomes or "{}")
            for indicator in indicators:
                key = (symbol, direction, fingerprint, indicator)
                item = groups.setdefault(key, {
                    "symbol": symbol, "direction": direction,
                    "triggered_indicator": indicator,
                    "threshold_fingerprint": fingerprint,
                    "thresholds": json.loads(thresholds), "trigger_count": 0,
                    "horizons": {h: [] for h in ("3h", "6h", "12h")},
                })
                item["trigger_count"] += 1
                for horizon in item["horizons"]:
                    if horizon in outcomes:
                        item["horizons"][horizon].append(outcomes[horizon])
        result = []
        for item in groups.values():
            for horizon, values in item["horizons"].items():
                measured = [x for x in values if x.get("status") == "measured"]
                matured_count = len(values)
                measured_count = len(measured)
                item["horizons"][horizon] = {
                    "matured": matured_count,
                    "measured": measured_count,
                    "unavailable": matured_count - measured_count,
                    "pending": item["trigger_count"] - matured_count,
                    "average_mark_return": (
                        sum(x["mark_to_market_return"] for x in measured) / measured_count
                        if measured_count else None
                    ),
                    "target_10pct_hit_rate": (
                        sum(bool(x["target_10pct_hit"]) for x in measured) / measured_count
                        if measured_count else None
                    ),
                    "average_max_favorable_excursion": (
                        sum(x["max_favorable_excursion"] for x in measured) / measured_count
                        if measured_count else None
                    ),
                    "average_max_adverse_excursion": (
                        sum(x["max_adverse_excursion"] for x in measured) / measured_count
                        if measured_count else None
                    ),
                }
            result.append(item)
        return result

    def latest_research_signals(self, limit=10):
        rows = self._db.execute(
            "SELECT id,symbol,direction,timestamp_ms,entry_price,threshold_fingerprint,"
            "thresholds,payload,outcomes FROM research_thresholds "
            "ORDER BY timestamp_ms DESC LIMIT ?", (max(0, int(limit)),)
        ).fetchall()
        return [{
            "signal_id": ident, "symbol": symbol, "direction": direction,
            "timestamp_ms": int(stamp), "entry_price": float(entry),
            "threshold_fingerprint": fingerprint,
            "thresholds": json.loads(thresholds or "{}"),
            "payload": json.loads(payload or "{}"),
            "outcomes": json.loads(outcomes or "{}"),
        } for ident, symbol, direction, stamp, entry, fingerprint, thresholds, payload, outcomes in rows]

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

    def save_ranking(self, timestamp_ms, candidates, timezone_name="Asia/Tehran"):
        local_date = super().save_ranking(timestamp_ms, candidates, timezone_name)
        for candidate in candidates:
            symbol = candidate.get("symbol")
            direction = candidate.get("direction")
            score = candidate.get("ranking_score")
            if not symbol or direction not in ("up", "down") or not isinstance(score, (int, float)):
                continue
            self._db.execute(
                """
                INSERT INTO daily_leaders
                    (local_date, symbol, direction, daily_best_score, daily_best_timestamp_ms, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(local_date, symbol, direction) DO UPDATE SET
                    daily_best_score=excluded.daily_best_score,
                    daily_best_timestamp_ms=excluded.daily_best_timestamp_ms,
                    payload=excluded.payload
                WHERE excluded.daily_best_score > daily_leaders.daily_best_score
                """,
                (local_date, str(symbol), direction, float(score), int(timestamp_ms),
                 json.dumps(candidate, separators=(",", ":"))),
            )
        self._db.execute(
            "DELETE FROM daily_leaders WHERE local_date NOT IN "
            "(SELECT local_date FROM daily_leaders GROUP BY local_date "
            "ORDER BY local_date DESC LIMIT 3)"
        )
        self._db.commit()
        return local_date

    def daily_leaders(self, local_date):
        rows = self._db.execute(
            "SELECT symbol, direction, daily_best_score, daily_best_timestamp_ms, payload "
            "FROM daily_leaders WHERE local_date = ?",
            (str(local_date),),
        ).fetchall()
        output = []
        for direction in ("down", "up"):
            group = sorted(
                (row for row in rows if row[1] == direction),
                key=lambda row: row[2], reverse=True,
            )
            for rank, (symbol, side, score, stamp, payload) in enumerate(group, 1):
                output.append({
                    **json.loads(payload),
                    "symbol": symbol,
                    "direction": side,
                    "daily_best_score": float(score),
                    "daily_best_timestamp_ms": int(stamp),
                    "daily_directional_rank": rank,
                    "top_ten_daily_leader": rank <= 10,
                })
        return output

    def prune_expired(self, now_ms=None):
        now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        cutoff = now_ms - self.retention_ms
        alert_cutoff = now_ms - self.alert_retention_ms
        self._db.execute("DELETE FROM snapshots WHERE timestamp_ms < ?", (cutoff,))
        self._db.execute("DELETE FROM candles WHERE candle_time < ?", (cutoff,))
        self._db.execute("DELETE FROM flow_baseline WHERE timestamp_ms < ?", (cutoff,))
        self._db.execute("DELETE FROM research_thresholds WHERE timestamp_ms < ?",
                         (now_ms - 30 * 24 * 60 * 60 * 1000,))
        self._db.execute("DELETE FROM alerts WHERE timestamp_ms < ?", (alert_cutoff,))
        self._db.execute("DELETE FROM alert_records WHERE timestamp_ms < ?", (alert_cutoff,))
        self._db.execute(
            "DELETE FROM daily_leaders WHERE local_date NOT IN "
            "(SELECT local_date FROM daily_leaders GROUP BY local_date "
            "ORDER BY local_date DESC LIMIT 3)"
        )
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
