from io import BytesIO
from math import exp, log
from datetime import datetime, timezone, timedelta
from PIL import Image, ImageDraw, ImageFont
from smc_breakout import candles_from_rows, build_all_smc_boxes, ob_price_bounds, first_post_creation_breakout

W,H=1200,1640
BG=(13,19,30); PANEL=(20,29,43); GRID=(48,61,78); TEXT=(225,233,243); MUTED=(145,160,179)
GREEN=(42,205,132); RED=(239,91,103); BLUE=(83,163,245); YELLOW=(242,190,83); PURPLE=(180,160,220)

def font(n):
    try:return ImageFont.truetype("DejaVuSans.ttf",n)
    except OSError:return ImageFont.load_default()

def valid(rows):
    return [r for r in (rows or []) if all(k in r and r[k] is not None for k in ("open","high","low","close"))]

def ema(v,p):
    if not v:return []
    a=2/(p+1); out=[v[0]]
    for x in v[1:]:out.append(a*x+(1-a)*out[-1])
    return out

def sma(v,p):
    return [sum(v[max(0,i-p+1):i+1])/len(v[max(0,i-p+1):i+1]) for i in range(len(v))]

def rsi_pair(rows):
    c=[float(x["close"]) for x in rows]
    if len(c)<2:return [],[]
    changes=[0.0]+[b-a for a,b in zip(c,c[1:])]
    gains=[max(x,0) for x in changes]; losses=[max(-x,0) for x in changes]
    def smma(v,p):
        if not v:return []
        out=[v[0]]
        for x in v[1:]:out.append((out[-1]*(p-1)+x)/p)
        return out
    ag,al=smma(gains,14),smma(losses,14)
    r=[50.0 if g+l==0 else 100.0 if l==0 else 100-100/(1+g/l) for g,l in zip(ag,al)]
    return r,sma(r,9)

def rsi_logreg_pair(rows):
    """LogReg overlay: RSI(14) with the engine-matched SMA(9) signal line."""
    rsi, _ = rsi_pair(rows)
    return rsi, sma(rsi, 9)

def smma(v,p):
    if not v:return []
    out=[v[0]]
    for x in v[1:]:out.append((out[-1]*(p-1)+x)/p)
    return out

def zlema(v,p):
    lag=max(0,(p-1)//2)
    return ema([x+(x-v[max(0,i-lag)]) for i,x in enumerate(v)],p)

def impulse_pair(rows):
    source=[(float(x["high"])+float(x["low"])+float(x["close"]))/3 for x in rows]
    line=[a-b for a,b in zip(zlema(source,34),smma(source,34))]
    return line,sma(line,9)

def macd_histogram(rows, fast=12, slow=26, signal=9):
    """Return standard 12/26/9 MACD histogram values for the 15m chart."""
    closes=[float(row["close"]) for row in rows]
    if len(closes)<slow+signal:
        return []
    macd=[a-b for a,b in zip(ema(closes,fast),ema(closes,slow))]
    signal_line=ema(macd,signal)
    return [value-line for value,line in zip(macd,signal_line)]

def wt_pair(rows):
    ap=[(float(x["high"])+float(x["low"])+float(x["close"]))/3 for x in rows]
    esa=ema(ap,10); dev=ema([abs(x-y) for x,y in zip(ap,esa)],10)
    ci=[(x-y)/(0.015*z) if z>1e-12 else 0 for x,y,z in zip(ap,esa,dev)]
    wt1=ema(ci,21)
    return wt1,sma(wt1,4)

def log_channel(rows, length=300, width=1.5):
    """NEXUS SMC 300-candle log-regression channel and RSI price overlay."""
    sample = rows[-length:]
    closes = [float(row["close"]) for row in sample]
    if len(closes) < length or any(value <= 0 for value in closes):
        return [], [], [], [], []
    logs = [log(value) for value in closes]
    count = len(logs)
    xs = list(range(count))
    mean_x = sum(xs) / count
    mean_y = sum(logs) / count
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = (
        sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, logs)) / denominator
        if denominator else 0.0
    )
    intercept = mean_y - slope * mean_x
    fitted = [intercept + slope * x for x in xs]
    residual_std = (
        sum((value - fit) ** 2 for value, fit in zip(logs, fitted)) / count
    ) ** 0.5
    upper = [exp(value + width * residual_std) for value in fitted]
    middle = [exp(value) for value in fitted]
    lower = [exp(value - width * residual_std) for value in fitted]
    rsi, rsi_signal = rsi_pair(sample)
    oscillator = [
        lo + (hi - lo) * (value - 30.0) / 40.0
        for lo, hi, value in zip(lower, upper, rsi)
    ]
    signal = [
        lo + (hi - lo) * (value - 30.0) / 40.0
        for lo, hi, value in zip(lower, upper, rsi_signal)
    ]
    return upper, middle, lower, oscillator, signal
def recent_boxes(rows,seconds):
    """Match NEXUS chart selection: newest historical first-close breakout per timeframe."""
    now=int(datetime.now(timezone.utc).timestamp()*1000)
    candles=candles_from_rows(rows,seconds,now)
    if len(candles)<202:return []
    blocks=[]; build_all_smc_boxes(candles,history_blocks=blocks)
    events=[]
    for kind,block in blocks:
        low,high=ob_price_bounds(block)
        found=None
        for index in range(block.created_index+1,len(candles)):
            candle=candles[index]
            if block.bias==1 and candle.close>high:
                found=(index,"BUY");break
            if block.bias==-1 and candle.close<low:
                found=(index,"SELL");break
        if found is None:continue
        idx,direction=found
        events.append({"direction":direction,"low":low,"high":high,
                       "created":candles[block.created_index].time,"time":candles[idx].time})
    events.sort(key=lambda x:-x["time"])
    return events[:1]

def zone_horizontal_bounds(visible, x0, x1, zone):
    """Map a fixed 34h support/resistance box to its visible candle-time span."""
    if not visible or not zone:
        return None
    try:
        created = zone.get("created_at")
        if not created:
            created = (datetime.fromisoformat(str(zone["valid_until"]).replace("Z", "+00:00"))
                       - timedelta(hours=34)).isoformat()
        stamp = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        start_ms = stamp.timestamp() * 1000.0
        times = [float(row["time"]) for row in visible]
        times = [v if v > 10_000_000_000 else v * 1000.0 for v in times]
        chart_start, chart_end = times[0], times[-1] + 3_600_000.0
        left_time = max(chart_start, start_ms)
        right_time = min(chart_end, start_ms + 34.0 * 3_600_000.0)
        if right_time <= left_time or chart_end <= chart_start:
            return None
        left = max(x0, int(x0 + (left_time-chart_start)/(chart_end-chart_start)*(x1-x0)))
        right = min(x1, int(x0 + (right_time-chart_start)/(chart_end-chart_start)*(x1-x0)))
        return (left, right) if right > left else None
    except (TypeError, ValueError, KeyError, OverflowError):
        return None


def draw_secondary_price_chart(im, symbol, h1, m30, m15, top, bottom):
    """Draw a full 1h OHLC + 300-candle LogReg chart, matching the primary chart style."""
    visible = valid(h1)[-120:]
    calc = valid(h1)[-300:]
    m30 = valid(m30)
    m15 = valid(m15)
    if len(visible) < 120 or len(calc) < 300 or len(m30) < 202 or len(m15) < 202:
        raise ValueError("داده کافی برای نمودار کامل یک‌ساعته بیت‌کوین موجود نیست")

    d = ImageDraw.Draw(im)
    d.rounded_rectangle((28, top, W-24, bottom), radius=18, fill=PANEL)
    d.text((42, top+14), f"{symbol}  |  1H PRICE + LOG REGRESSION", font=font(27), fill=TEXT)
    d.text((44, top+48), "300-CANDLE LOG REGRESSION / 120 CLOSED 1H CANDLES / 30M-15M SMC", font=font(14), fill=MUTED)

    x0, x1 = 62, W-38
    y0, y1 = top+88, bottom-42
    upper, middle, lower, oscillator, signal = log_channel(calc, length=300, width=1.5)
    upper, middle, lower, oscillator, signal = (
        values[-len(visible):] for values in (upper, middle, lower, oscillator, signal)
    )
    highs = [float(row["high"]) for row in visible]
    lows = [float(row["low"]) for row in visible]
    pmin = min(lows + lower)
    pmax = max(highs + upper)
    pad = max((pmax-pmin)*.08, 1e-12)
    pmin -= pad
    pmax += pad

    def py(value):
        return int(y1 - (value-pmin)/(pmax-pmin)*(y1-y0))

    step = (x1-x0)/len(visible)
    bw = max(2, int(step*.58))
    for j in range(5):
        yy = y0 + j*(y1-y0)//4
        d.line((x0, yy, x1, yy), fill=GRID, width=1)

    upper_points = []
    middle_points = []
    lower_points = []
    for i, (u, m, lo) in enumerate(zip(upper, middle, lower)):
        xx = int(x0+(i+.5)*step)
        upper_points.append((xx, py(u)))
        middle_points.append((xx, py(m)))
        lower_points.append((xx, py(lo)))
    layer = Image.new("RGBA", im.size, (0,0,0,0))
    ld = ImageDraw.Draw(layer)
    ld.polygon(upper_points + list(reversed(lower_points)), fill=(126,87,194,25))
    im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
    d = ImageDraw.Draw(im)
    d.line(upper_points, fill=PURPLE, width=3)
    d.line(middle_points, fill=(145,145,165), width=2)
    d.line(lower_points, fill=PURPLE, width=3)
    d.text((x0+8,y0+7), "LOG REGRESSION CHANNEL (300-CANDLE CALC)", font=font(14), fill=(210,190,235))

    for i, candle in enumerate(visible):
        xx = int(x0+(i+.5)*step)
        op, cl = float(candle["open"]), float(candle["close"])
        hi, lo = float(candle["high"]), float(candle["low"])
        color = GREEN if cl >= op else RED
        d.line((xx,py(hi),xx,py(lo)), fill=color, width=2)
        a,b = sorted((py(op),py(cl)))
        d.rectangle((xx-bw//2,a,xx+bw//2,max(a+2,b)), fill=color)

    if len(oscillator) > 1 and len(signal) == len(oscillator):
        d.line([(int(x0+(i+.5)*step),py(v)) for i,v in enumerate(oscillator)], fill=(178,90,255), width=5)
        d.line([(int(x0+(i+.5)*step),py(v)) for i,v in enumerate(signal)], fill=(255,205,65), width=4)
        d.text((x0+8,y0+27), "RSI(14)  /  RSI SIGNAL", font=font(13), fill=(225,215,240))

    htimes = [int(float(row["time"])) for row in visible]
    def cx(stamp):
        if stamp > 10_000_000_000:
            stamp //= 1000
        idx = min(range(len(htimes)), key=lambda i: abs(
            (htimes[i]//1000 if htimes[i] > 10_000_000_000 else htimes[i])-stamp
        ))
        return int(x0+(idx+.5)*step)

    for events, hours, label in (
        (recent_boxes(m30[-240:],1800),5.0,"30M"),
        (recent_boxes(m15[-480:],900),1.75,"15M"),
    ):
        for event in events:
            color = GREEN if str(event["direction"]).lower() in ("1","buy","bullish") else RED
            left = cx(event["created"])
            right = min(x1,max(left+4,int(left+hours*step)))
            first, second = py(event["high"]), py(event["low"])
            box_top, box_bottom = min(first,second), max(first,second)
            overlay = Image.new("RGBA", im.size, (0,0,0,0))
            od = ImageDraw.Draw(overlay)
            od.rectangle((left,box_top,right,box_bottom), fill=(*color,34), outline=(*color,245), width=3)
            im = Image.alpha_composite(im.convert("RGBA"),overlay).convert("RGB")
            d = ImageDraw.Draw(im)
            d.text((left+4,max(y0,box_top+2)),f"{label} SMC",font=font(12),fill=color)

    d = ImageDraw.Draw(im)
    d.text((x0,bottom-31),f"Last 1H close: {float(visible[-1]['close']):.8g} | 120 candles",font=font(15),fill=MUTED)
    return im


def render_chart(symbol,h1,m30,m15,btc_h1,zone=None,btc_m30=None,btc_m15=None):
    h1=valid(h1); m30=valid(m30); m15=valid(m15); btc_h1=valid(btc_h1)
    btc_m30 = valid(btc_m30 if btc_m30 is not None else (m30 if symbol == "PF_XBTUSD" else []))
    btc_m15 = valid(btc_m15 if btc_m15 is not None else (m15 if symbol == "PF_XBTUSD" else []))
    if len(h1)<120 or len(m30)<202 or len(m15)<202 or len(btc_h1)<120 or len(btc_m30)<202 or len(btc_m15)<202:
        raise ValueError("داده کافی برای ساخت تصویر هم‌فرمت NEXUS موجود نیست")
    visible=h1[-120:]; calc=h1[-300:]
    im=Image.new("RGB",(W,1500 if symbol == "PF_XBTUSD" else H),BG); d=ImageDraw.Draw(im)
    d.text((42,24),f"NEXUS FUTURES  |  {symbol}",font=font(34),fill=TEXT)
    d.text((44,72),"1H PRICE / LOG REGRESSION + RSI OVERLAY / 30M-15M SMC / DUAL WAVETREND",font=font(16),fill=MUTED)
    x0,x1,y0,y1=62,W-38,125,600
    d.rounded_rectangle((28,108,W-24,620),radius=18,fill=PANEL)
    upper,middle,lower,oscillator,signal=log_channel(calc,length=300,width=1.5)
    upper,middle,lower,oscillator,signal = (
        values[-len(visible):] for values in (upper,middle,lower,oscillator,signal)
    )
    highs=[float(x["high"]) for x in visible]; lows=[float(x["low"]) for x in visible]
    zone_values = [float(zone[k]) for k in ("low","high")] if zone and zone.get("low") is not None and zone.get("high") is not None else []
    pmin=min(lows+lower+zone_values); pmax=max(highs+upper+zone_values); pad=max((pmax-pmin)*.08,1e-12); pmin-=pad;pmax+=pad
    def py(v):return int(y1-(v-pmin)/(pmax-pmin)*(y1-y0))
    step=(x1-x0)/len(visible); bw=max(2,int(step*.58))
    for j in range(5):
        yy=y0+j*(y1-y0)//4; d.line((x0,yy,x1,yy),fill=GRID,width=1)
    # Stored 10x1h support/resistance box: preserve the original level on every chart.
    if zone and zone_values:
        # The fixed box is visible for 34h from its original creation timestamp.
        box_span = zone_horizontal_bounds(visible, x0, x1, zone)
        if box_span:
            zleft, zright = box_span
            zlow, zhigh = sorted((float(zone["low"]), float(zone["high"])))
            zcolor = GREEN if zone.get("side") == "BUY" else RED
            ztop, zbottom = py(zhigh), py(zlow)
            overlay = Image.new("RGBA", im.size, (0,0,0,0))
            od = ImageDraw.Draw(overlay)
            od.rectangle((zleft, ztop, zright, zbottom), fill=(*zcolor, 34), outline=(*zcolor, 235), width=3)
            im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
            d = ImageDraw.Draw(im)
            label = "10x1H SUPPORT BOX" if zone.get("side") == "BUY" else "10x1H RESISTANCE BOX"
            d.text((zleft+8, max(y0, min(y1-22, ztop+4))), f"{label}  {zlow:.8g} - {zhigh:.8g}", font=font(15), fill=zcolor)
            d.text((zleft+8, y0+4), f"Box displayed until: {zone.get('valid_until', '34h from creation')}", font=font(13), fill=zcolor)

    # regression channel behind candles
    pts_u=[];pts_m=[];pts_l=[]
    for i,(u,m,l) in enumerate(zip(upper,middle,lower)):
        xx=int(x0+(i+.5)*step)
        pts_u.append((xx,py(u)));pts_m.append((xx,py(m)));pts_l.append((xx,py(l)))
    layer=Image.new("RGBA",im.size,(0,0,0,0));ld=ImageDraw.Draw(layer)
    ld.polygon(pts_u+list(reversed(pts_l)),fill=(126,87,194,25))
    im=Image.alpha_composite(im.convert("RGBA"),layer).convert("RGB");d=ImageDraw.Draw(im)
    d.line(pts_u,fill=PURPLE,width=3);d.line(pts_m,fill=(145,145,165),width=2);d.line(pts_l,fill=PURPLE,width=3)
    d.text((x0+8,y0+8),"LOG REGRESSION CHANNEL (300-CANDLE CALC)",font=font(15),fill=(210,190,235))
    for i,c in enumerate(visible):
        xx=int(x0+(i+.5)*step);op=float(c["open"]);cl=float(c["close"]);hi=float(c["high"]);lo=float(c["low"])
        col=GREEN if cl>=op else RED
        d.line((xx,py(hi),xx,py(lo)),fill=col,width=2)
        a,b=sorted((py(op),py(cl)));d.rectangle((xx-bw//2,a,xx+bw//2,max(a+2,b)),fill=col)

    # RSI(14) and Signal SMA9 are always visible on the main price chart.
    if len(oscillator) > 1 and len(signal) == len(oscillator):
        # log_channel maps RSI and its engine-matched SMA9 signal into the LogReg price channel.
        osc_points=[(int(x0+(i+.5)*step),py(v)) for i,v in enumerate(oscillator)]
        sig_points=[(int(x0+(i+.5)*step),py(v)) for i,v in enumerate(signal)]
        d.line(osc_points,fill=(178,90,255),width=5)
        d.line(sig_points,fill=(255,205,65),width=4)
        d.text((x0+8,y0+28),"RSI(14) ━   RSI SIGNAL ━",font=font(14),fill=(225,215,240))

    # Latest symbol-specific SMC zones: 10x30m and 7x15m candles.
    htimes=[int(float(x["time"])) for x in visible]
    def cx(stamp):
        if stamp>10_000_000_000:stamp//=1000
        ix=min(range(len(htimes)),key=lambda i:abs((htimes[i]//1000 if htimes[i]>10_000_000_000 else htimes[i])-stamp))
        return int(x0+(ix+.5)*step)
    for events,hrs,label in ((recent_boxes(m30[-240:],1800),5.0,"30M"),(recent_boxes(m15[-480:],900),1.75,"15M")):
        for ev in events:
            col=GREEN if str(ev["direction"]).lower() in ("1","buy","bullish") else RED
            left=cx(ev["created"]);right=min(x1,max(left+4,int(left+hrs*step)))
            top=py(ev["high"]);bottom=py(ev["low"])
            if bottom<top:top,bottom=bottom,top
            overlay=Image.new("RGBA",im.size,(0,0,0,0));od=ImageDraw.Draw(overlay)
            od.rectangle((left,top,right,bottom),fill=(*col,34),outline=(*col,245),width=3)
            im=Image.alpha_composite(im.convert("RGBA"),overlay).convert("RGB");d=ImageDraw.Draw(im)
            d.text((left+4,max(y0,top+2)),f"{label} SMC",font=font(12),fill=col)
    d=ImageDraw.Draw(im);d.text((x0,575),f"Last 1H close: {float(visible[-1]['close']):.8g} | 120 candles",font=font(16),fill=MUTED)

    def panel(top,bottom,title):
        d.rounded_rectangle((28,top-12,W-24,bottom+12),radius=16,fill=PANEL)
        d.text((48,top-4),title,font=font(22),fill=TEXT)
        return 62,W-42,top+36,bottom-12
    def wt_panel(top,bottom,rows,title):
        px0,px1,ct,cb=panel(top,bottom,title)
        px0,px1=42,W-42
        a,b=wt_pair(valid(rows)[-40:]);lo=min(a+b);hi=max(a+b);pad=max((hi-lo)*.12,1e-9);lo-=pad;hi+=pad
        def wy(v):return int(cb-(v-lo)/(hi-lo)*(cb-ct))
        if lo<=0<=hi:d.line((px0,wy(0),px1,wy(0)),fill=GRID,width=1)
        d.line([(int(px0+i*(px1-px0)/max(len(a)-1,1)),wy(v)) for i,v in enumerate(a)],fill=BLUE,width=5)
        d.line([(int(px0+i*(px1-px0)/max(len(b)-1,1)),wy(v)) for i,v in enumerate(b)],fill=YELLOW,width=4)
        d.text((48,top-4),title+"  •  LAST 40 × 1H",font=font(22),fill=TEXT)

    if symbol == "PF_XBTUSD":
        # Preserve the standalone BTC image exactly: its original MACD and WaveTrend layout stays intact.
        px0,px1,ct,cb=panel(650,795,"1H  •  IMPULSE MACD (line / signal)")
        iline,isignal=impulse_pair(calc)
        if iline and isignal:
            vals=iline[-50:]+isignal[-50:];lo=min(vals);hi=max(vals);pad=max((hi-lo)*.12,1e-9);lo-=pad;hi+=pad
            def iy(v):return int(cb-(v-lo)/(hi-lo)*(cb-ct))
            d.line([(int(px0+i*(px1-px0)/max(len(iline[-50:])-1,1)),iy(v)) for i,v in enumerate(iline[-50:])],fill=BLUE,width=4)
            d.line([(int(px0+i*(px1-px0)/max(len(isignal[-50:])-1,1)),iy(v)) for i,v in enumerate(isignal[-50:])],fill=YELLOW,width=3)
        wt_panel(810,995,h1[-40:],f"{symbol} • WAVETREND WT1/WT2")
        wt_panel(1010,1195,btc_h1[-40:],"PF_XBTUSD • WAVETREND WT1/WT2")
        px0,px1,ct,cb=panel(1210,1470,"15M  •  MACD HISTOGRAM (12, 26, 9)")
        hist=macd_histogram(m15)[-60:]
        if hist:
            max_abs=max(max((abs(value) for value in hist),default=0.0),1e-12)
            zero=(ct+cb)//2
            d.line((px0,zero,px1,zero),fill=GRID,width=2)
            step=(px1-px0)/len(hist)
            bar_width=max(2,int(step*.62))
            for i,value in enumerate(hist):
                previous=hist[i-1] if i else value
                if value>=0:
                    color=GREEN if value>=previous else (126,211,157)
                else:
                    color=RED if value<=previous else (245,145,151)
                x=int(px0+(i+.5)*step)
                y=int(zero-(value/max_abs)*(cb-ct)*.43)
                d.rectangle((x-bar_width//2,min(zero,y),x+bar_width//2,max(zero,y)),fill=color)
            d.text((px0,cb-2),"Positive rising",font=font(12),fill=GREEN)
            d.text((px0+190,cb-2),"Positive fading",font=font(12),fill=(126,211,157))
            d.text((px0+390,cb-2),"Negative falling",font=font(12),fill=RED)
            d.text((px0+590,cb-2),"Negative recovering",font=font(12),fill=(245,145,151))
    else:
        # Altcoin images replace both MACD panels with a full BTC 1h price chart.
        im = draw_secondary_price_chart(im, "PF_XBTUSD", btc_h1, btc_m30, btc_m15, 650, 1160)
        d = ImageDraw.Draw(im)
        wt_panel(1180,1380,h1[-40:],f"{symbol} • WAVETREND WT1/WT2")
        wt_panel(1400,1600,btc_h1[-40:],"PF_XBTUSD • WAVETREND WT1/WT2")

    out=BytesIO();im.save(out,format="PNG",optimize=True);return out.getvalue()
