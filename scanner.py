import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
import pandas as pd

BASE = "https://futures.kraken.com"
LOOKBACK = int(os.getenv("LOGREG_LENGTH", "300"))
RSI_LENGTH = int(os.getenv("RSI_LENGTH", "14"))
RSI_SIGNAL_LENGTH = int(os.getenv("RSI_SIGNAL_LENGTH", "9"))
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "45"))
WORKERS = int(os.getenv("WORKERS", "8"))
TOP_N = 10
STATE = Path("state.json")
CANDIDATES_FILE = Path("top10.json")
TEHRAN = ZoneInfo("Asia/Tehran")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def indicators(frame):
    c = frame.close.astype(float)
    logc = np.log(c.clip(lower=1e-12))
    x = np.arange(LOOKBACK, dtype=float)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    # Rolling OLS slope/intercept on log(close); centerline is fitted value at latest x.
    slope = logc.rolling(LOOKBACK).apply(
        lambda y: float(np.dot(y - np.mean(y), xc) / denom), raw=True
    )
    intercept = logc.rolling(LOOKBACK).mean() - slope * x.mean()
    lr_mid = np.exp(intercept + slope * x[-1])
    lr_slope_pct = (np.exp(slope) - 1.0) * 100.0

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / RSI_LENGTH, adjust=False, min_periods=RSI_LENGTH).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / RSI_LENGTH, adjust=False, min_periods=RSI_LENGTH).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(100)
    rsi_sig = rsi.rolling(RSI_SIGNAL_LENGTH).mean()

    ema_fast = c.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = c.ewm(span=MACD_SLOW, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_sig = macd.ewm(span=MACD_SIGNAL, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    out = pd.DataFrame({
        "open": frame.open.astype(float) if "open" in frame else c,
        "high": frame.high.astype(float) if "high" in frame else c,
        "low": frame.low.astype(float) if "low" in frame else c,
        "close": c,
        "volume": frame.volume.astype(float) if "volume" in frame else 0.0,
        "lr_mid": lr_mid,
        "lr_slope_pct": lr_slope_pct,
        "rsi": rsi,
        "rsi_sig": rsi_sig,
        "macd": macd,
        "macd_sig": macd_sig,
        "ema20": ema20,
        "ema9": ema9,
        "ema21": ema21,
    })
    return out


def crossed_up(a, b, i):
    return a.iloc[i - 1] <= b.iloc[i - 1] and a.iloc[i] > b.iloc[i]


def crossed_down(a, b, i):
    return a.iloc[i - 1] >= b.iloc[i - 1] and a.iloc[i] < b.iloc[i]


def detect_hourly(frame):
    if len(frame) < LOOKBACK + RSI_LENGTH + RSI_SIGNAL_LENGTH + 5:
        return None
    d = indicators(frame).dropna(subset=["lr_mid", "rsi_sig", "macd_sig"])
    if len(d) < 4:
        return None
    start = max(1, len(d) - 3)
    buy_rsi = buy_macd = sell_rsi = sell_macd = None
    for i in range(start, len(d)):
        if crossed_up(d.rsi, d.rsi_sig, i) and d.close.iloc[i] < d.lr_mid.iloc[i]:
            buy_rsi = i
        if crossed_up(d.macd, d.macd_sig, i) and d.macd.iloc[i] < 0:
            buy_macd = i
        if crossed_down(d.rsi, d.rsi_sig, i) and d.close.iloc[i] > d.lr_mid.iloc[i]:
            sell_rsi = i
        if crossed_down(d.macd, d.macd_sig, i) and d.macd.iloc[i] > 0:
            sell_macd = i

    last = len(d) - 1
    slope = float(d.lr_slope_pct.iloc[last])
    if slope > 0 and buy_rsi is not None and buy_macd is not None:
        return {
            "side": "BUY", "rank_score": slope,
            "rsi_cross": d.index[buy_rsi].isoformat(),
            "macd_cross": d.index[buy_macd].isoformat(),
            "hour_candle": d.index[last].isoformat(),
            "price": float(d.close.iloc[last]),
            "lr_mid": float(d.lr_mid.iloc[last]),
        }
    if slope < 0 and sell_rsi is not None and sell_macd is not None:
        return {
            "side": "SELL", "rank_score": abs(slope),
            "rsi_cross": d.index[sell_rsi].isoformat(),
            "macd_cross": d.index[sell_macd].isoformat(),
            "hour_candle": d.index[last].isoformat(),
            "price": float(d.close.iloc[last]),
            "lr_mid": float(d.lr_mid.iloc[last]),
        }
    return None


def closed_candles(frame, timeframe_seconds, now=None):
    if frame is None or frame.empty:
        return frame
    now = now or pd.Timestamp.now(tz="UTC")
    # Kraken chart timestamps are candle opening times in milliseconds.
    latest_open = frame.index[-1]
    if latest_open.tzinfo is None:
        latest_open = latest_open.tz_localize("UTC")
    if (now - latest_open).total_seconds() < timeframe_seconds:
        return frame.iloc[:-1]
    return frame


def trigger_15m(frame, side):
    """15m momentum confirmation: fresh RSI/RSI-signal cross, MACD alignment and EMA20."""
    if frame is None or len(frame) < 40:
        return None
    d = indicators(frame).dropna(subset=["rsi_sig", "macd_sig"])
    if len(d) < 4:
        return None
    # Cross on either of the last two completed 15m candles.
    for i in range(len(d) - 1, max(0, len(d) - 3), -1):
        if side == "BUY":
            crossed = crossed_up(d.rsi, d.rsi_sig, i)
            aligned = d.macd.iloc[i] > d.macd_sig.iloc[i] and d.close.iloc[i] > d.ema20.iloc[i]
        else:
            crossed = crossed_down(d.rsi, d.rsi_sig, i)
            aligned = d.macd.iloc[i] < d.macd_sig.iloc[i] and d.close.iloc[i] < d.ema20.iloc[i]
        if crossed and aligned:
            return d.index[i].isoformat()
    return None


def trigger_5m(frame, side):
    """5m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 30:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None


def rank_candidates(items, limit=TOP_N):
    valid = [x for x in items if x and x.get("rank_score", 0) > 0]
    return sorted(valid, key=lambda x: x["rank_score"], reverse=True)[:limit]


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    async with session.post(url, json={"chat_id": chat, "text": message}, timeout=20) as response:
        response.raise_for_status()
        return bool((await response.json()).get("ok"))


def load_state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates):
    CANDIDATES_FILE.write_text(json.dumps(candidates, ensure_ascii=False, indent=2))


async def scan_hourly_symbol(session, sem, symbol):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            candidate = detect_hourly(frame)
            if candidate:
                candidate["symbol"] = symbol
            return candidate
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


async def check_entry(session, sem, candidate):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame15, frame5 = await asyncio.gather(
                candles(session, symbol, "15m", 100),
                candles(session, symbol, "5m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame15 = closed_candles(frame15, 15 * 60, now)
            frame5 = closed_candles(frame5, 5 * 60, now)
            t15 = trigger_15m(frame15, side)
            if not t15:
                return None
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "price": float(frame5.close.iloc[-1]),
                "lr_mid": candidate["lr_mid"], "trigger_15m": t15, "trigger_5m": t5,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        while time.monotonic() < deadline:
            cycle += 1
            logging.info("Cycle %d: scanning 1h setups", cycle)
            hourly = await asyncio.gather(*(scan_hourly_symbol(session, sem, s) for s in symbols))
            candidates = rank_candidates(hourly, TOP_N)
            save_candidates(candidates)
            signature = "|".join(f"{c['symbol']}:{c['side']}" for c in candidates)
            if state.get("__top10_signature__") != signature:
                if candidates:
                    lines = ["🏆 فهرست ۱۰ ارز برتر آماده پایش (رتبه‌بندی بر اساس شیب LogReg):"]
                    for n, c in enumerate(candidates, 1):
                        arrow = "🟢 BUY" if c["side"] == "BUY" else "🔴 SELL"
                        lines.append(f"{n}. {arrow} {c['symbol']} | شیب: {c['rank_score']:.5f}%")
                    list_sent = await telegram(session, "\n".join(lines))
                else:
                    list_sent = await telegram(session, "فهرست ده ارز برتر فعلاً خالی است؛ هیچ ارز واجد شرایط یک‌ساعته نیست.")
                if list_sent:
                    state["__top10_signature__"] = signature

            entries = await asyncio.gather(*(check_entry(session, sem, c) for c in candidates))
            for entry in entries:
                if not entry:
                    continue
                key = f"{entry['symbol']}:{entry['side']}:{entry['hour_candle']}:{entry['trigger_5m']}"
                if state.get(entry["symbol"]) == key:
                    continue
                label = "🟢 BUY" if entry["side"] == "BUY" else "🔴 SELL"
                message = (
                    f"{label} | {entry['symbol']}\n"
                    f"قیمت ورود: {entry['price']:.8g}\n"
                    f"شیب LogReg یک‌ساعته: {entry['rank_score']:.5f}%\n"
                    f"محور میانی LogReg: {entry['lr_mid']:.8g}\n"
                    f"تریگر 15m: {entry['trigger_15m']}\n"
                    f"تریگر 5m: {entry['trigger_5m']}\n"
                    f"زمان تهران: {tehran_now()}\n"
                    "تأیید: ستاپ 1h + تریگر 15m + شکست 5m با حجم"
                )
                logging.info(message.replace("\n", " | "))
                delivered = await telegram(session, message)
                if delivered:
                    state[entry["symbol"]] = key
            save_state(state)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))


if __name__ == "__main__":
    asyncio.run(main())
