import asyncio, json, logging, os, time
from datetime import datetime, timezone
from pathlib import Path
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
STATE = Path("state.json")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def indicators(frame):
    c = frame.close.astype(float)
    logc = np.log(c.clip(lower=1e-12))
    x = np.arange(LOOKBACK, dtype=float)
    # TradingView-style log regression centerline: linear regression on ln(close),
    # transformed back to price. Default window is 300 candles.
    lr = logc.rolling(LOOKBACK).apply(lambda y: np.polyfit(x, y, 1)[1] + np.polyfit(x, y, 1)[0] * x[-1], raw=True)
    lr_mid = np.exp(lr)
    lr_slope = lr.diff()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/RSI_LENGTH, adjust=False, min_periods=RSI_LENGTH).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/RSI_LENGTH, adjust=False, min_periods=RSI_LENGTH).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100/(1+rs)
    rsi = rsi.fillna(100)
    rsi_sig = rsi.rolling(RSI_SIGNAL_LENGTH).mean()
    ema_fast = c.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = c.ewm(span=MACD_SLOW, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_sig = macd.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return pd.DataFrame({"close":c,"lr_mid":lr_mid,"lr_slope":lr_slope,"rsi":rsi,
                         "rsi_sig":rsi_sig,"macd":macd,"macd_sig":macd_sig})

def crossed_up(a,b,i):
    return a.iloc[i-1] <= b.iloc[i-1] and a.iloc[i] > b.iloc[i]

def crossed_down(a,b,i):
    return a.iloc[i-1] >= b.iloc[i-1] and a.iloc[i] < b.iloc[i]

def detect(frame):
    if len(frame) < LOOKBACK + RSI_LENGTH + RSI_SIGNAL_LENGTH + 5:
        return None
    d=indicators(frame).dropna()
    if len(d)<4: return None
    # Search the three most recent hourly candles, including the live candle if Kraken returns it.
    start=max(1,len(d)-3)
    buy_rsi=buy_macd=sell_rsi=sell_macd=None
    for i in range(start,len(d)):
        if crossed_up(d.rsi,d.rsi_sig,i) and d.rsi.iloc[i] < d.lr_mid.iloc[i]:
            buy_rsi=i
        if crossed_up(d.macd,d.macd_sig,i) and d.macd.iloc[i] < 0:
            buy_macd=i
        if crossed_down(d.rsi,d.rsi_sig,i) and d.rsi.iloc[i] > d.lr_mid.iloc[i]:
            sell_rsi=i
        if crossed_down(d.macd,d.macd_sig,i) and d.macd.iloc[i] > 0:
            sell_macd=i
    last=len(d)-1
    rising=d.lr_slope.iloc[last] > 0
    falling=d.lr_slope.iloc[last] < 0
    if rising and buy_rsi is not None and buy_macd is not None:
        return {"side":"BUY","rsi_cross":str(d.index[buy_rsi]),"macd_cross":str(d.index[buy_macd]),
                "price":float(d.close.iloc[last]),"lr_mid":float(d.lr_mid.iloc[last])}
    if falling and sell_rsi is not None and sell_macd is not None:
        return {"side":"SELL","rsi_cross":str(d.index[sell_rsi]),"macd_cross":str(d.index[sell_macd]),
                "price":float(d.close.iloc[last]),"lr_mid":float(d.lr_mid.iloc[last])}
    return None

async def get_json(session,url,params=None):
    async with session.get(url,params=params,timeout=aiohttp.ClientTimeout(total=20)) as r:
        r.raise_for_status()
        return await r.json()

async def instruments(session):
    data=await get_json(session,BASE+"/derivatives/api/v3/instruments")
    rows=data.get("instruments",[])
    return sorted({x.get("symbol") for x in rows if x.get("symbol","").startswith("PF_")
                   and x.get("tradeable",True) and x.get("suspended",False) is False})

async def candles(session,symbol):
    data=await get_json(session,f"{BASE}/api/charts/v1/trade/{symbol}/1h",{"count":LOOKBACK+30})
    rows=data.get("candles",[])
    if not rows: return None
    df=pd.DataFrame(rows)
    df["time"]=pd.to_datetime(df["time"],unit="ms",utc=True)
    df=df.set_index("time").sort_index()
    for col in ("open","high","low","close","volume"): 
        if col in df: df[col]=pd.to_numeric(df[col],errors="coerce")
    return df.dropna(subset=["close"])

async def telegram(session,text):
    token=os.getenv("TELEGRAM_BOT_TOKEN"); chat=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; signal logged but not delivered.")
        return False
    url=f"https://api.telegram.org/bot{token}/sendMessage"
    async with session.post(url,json={"chat_id":chat,"text":text},timeout=20) as r:
        r.raise_for_status(); result=await r.json()
        return bool(result.get("ok"))

def load_state():
    try: return json.loads(STATE.read_text())
    except (OSError,ValueError): return {}

def save_state(state):
    STATE.write_text(json.dumps(state,ensure_ascii=False,indent=2))

async def scan_symbol(session,sem,symbol):
    async with sem:
        try:
            frame=await candles(session,symbol)
            if frame is None: return None
            signal=detect(frame)
            return (symbol,signal,frame.index[-1].isoformat())
        except Exception as exc:
            logging.warning("%s: %s",symbol,exc); return None

async def main():
    connector=aiohttp.TCPConnector(limit=WORKERS)
    runtime=max(60,int(os.getenv("SCAN_RUNTIME_SECONDS","210")))
    deadline=time.monotonic()+runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols=await instruments(session)
        logging.info("Loaded %d active PF futures contracts",len(symbols))
        state=load_state(); sem=asyncio.Semaphore(WORKERS)
        cycle=0
        while time.monotonic()<deadline:
            cycle+=1
            logging.info("Scan cycle %d",cycle)
            results=await asyncio.gather(*(scan_symbol(session,sem,s) for s in symbols))
            for item in results:
                if not item: continue
                symbol,signal,candle_time=item
                if not signal: continue
                key=f"{symbol}:{signal['side']}:{candle_time}"
                if state.get(symbol)==key: continue
                stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                message=(f"{'🟢 BUY' if signal['side']=='BUY' else '🔴 SELL'} | {symbol}\\n"
                         f"قیمت: {signal['price']:.8g}\\nLogReg وسط: {signal['lr_mid']:.8g}\\n"
                         f"کندل یک‌ساعته: {candle_time}\\nکشف: {stamp}\\n"
                         "شرایط: LogReg + RSI cross + MACD cross")
                logging.info(message.replace("\\n"," | "))
                delivered=await telegram(session,message)
                if delivered:
                    state[symbol]=key
                else:
                    logging.warning("%s signal remains unacknowledged and will be retried",symbol)
            save_state(state)
            remaining=deadline-time.monotonic()
            if remaining>0: await asyncio.sleep(min(POLL_SECONDS,remaining))

if __name__=="__main__":
    asyncio.run(main())
