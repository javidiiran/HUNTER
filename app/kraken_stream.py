"""Public Kraken Unified WebSocket v2 market-data stream for Futures only."""
from __future__ import annotations
from collections import defaultdict,deque,OrderedDict
from datetime import datetime
from decimal import Decimal
import json,threading,time,zlib,websocket

class KrakenMarketStream:
    URL="wss://uws.kraken.com/v2/public"
    def __init__(self,book_depth=100,trade_limit=5000,book_update_limit=2000):
        self.book_depth=int(book_depth);self.trade_limit=int(trade_limit);self.book_update_limit=int(book_update_limit)
        self._lock=threading.RLock();self._trades=defaultdict(lambda:deque(maxlen=self.trade_limit))
        self._trade_seen=defaultdict(set);self._trade_seen_order=defaultdict(deque)
        self._book_updates=defaultdict(lambda:deque(maxlen=self.book_update_limit))
        self._book_generation=defaultdict(int)
        self._interval_bars=defaultdict(OrderedDict);self._books={};self._book_valid={}
        self._needs_book_resync=set();self._symbols=[];self._thread=None;self._stop=threading.Event()
        self._ws=None;self.status="stopped";self.last_message_ms=None;self.last_heartbeat_ms=None;self.last_error=None
        self.session_started_ms=None
        self._subscribed=defaultdict(set);self._subscription_errors={}

    @staticmethod
    def _time_ms(value):
        if isinstance(value,(int,float,Decimal)):
            n=int(value);return n if n>10**12 else n*1000
        if isinstance(value,str):return int(datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()*1000)
        return None
    @staticmethod
    def _digits(value):return format(Decimal(value),"f").replace(".","").lstrip("0")
    def _checksum(self,book):
        asks=sorted(book["asks"].items(),key=lambda x:x[0])[:10]
        bids=sorted(book["bids"].items(),key=lambda x:x[0],reverse=True)[:10]
        raw="".join(self._digits(p)+self._digits(q) for p,q in asks+bids)
        return zlib.crc32(raw.encode())&0xffffffff

    def _apply_book(self,item,kind):
        symbol=item.get("symbol")
        if not symbol:return
        with self._lock:
            if kind=="snapshot":
                # A fresh snapshot starts a new checksum-continuous OFI segment.
                self._book_generation[symbol] += 1
                self._book_updates[symbol].clear()
                book={"bids":{},"asks":{}}
                for side in ("bids","asks"):
                    for level in item.get(side,[]) or []:
                        p=Decimal(str(level["price"]));q=Decimal(str(level["qty"]))
                        if q>0:book[side][p]=q
                self._books[symbol]=book
                valid=item.get("checksum") is not None and self._checksum(book)==int(item["checksum"])
                self._book_valid[symbol]=valid
                if not valid:
                    self._books.pop(symbol,None)
                    self._book_updates[symbol].clear()
                    self._needs_book_resync.add(symbol)
                return
            if kind!="update":return
            book=self._books.get(symbol)
            if book is None:self._book_valid[symbol]=False;self._needs_book_resync.add(symbol);return
            old_bid=max(book["bids"]) if book["bids"] else None;old_ask=min(book["asks"]) if book["asks"] else None
            old_bid_qty=book["bids"].get(old_bid,Decimal("0")) if old_bid is not None else Decimal("0")
            old_ask_qty=book["asks"].get(old_ask,Decimal("0")) if old_ask is not None else Decimal("0")
            for side in ("bids","asks"):
                for level in item.get(side,[]) or []:
                    p=Decimal(str(level["price"]));q=Decimal(str(level["qty"]))
                    if q<=0:book[side].pop(p,None)
                    else:book[side][p]=q
            for side,reverse in (("bids",True),("asks",False)):
                book[side]=dict(sorted(book[side].items(),key=lambda x:x[0],reverse=reverse)[:self.book_depth])
            if item.get("checksum") is None or self._checksum(book)!=int(item["checksum"]):
                self._book_valid[symbol]=False
                self._books.pop(symbol,None)
                self._book_updates[symbol].clear()
                self._needs_book_resync.add(symbol)
                return
            new_bid=max(book["bids"]) if book["bids"] else None;new_ask=min(book["asks"]) if book["asks"] else None
            new_bid_qty=book["bids"].get(new_bid,Decimal("0")) if new_bid is not None else Decimal("0")
            new_ask_qty=book["asks"].get(new_ask,Decimal("0")) if new_ask is not None else Decimal("0")
            bid_component=(new_bid_qty if old_bid is None or (new_bid is not None and new_bid>old_bid)
                else -old_bid_qty if new_bid is None or new_bid<old_bid else new_bid_qty-old_bid_qty)
            ask_component=(-new_ask_qty if old_ask is None or (new_ask is not None and new_ask<old_ask)
                else old_ask_qty if new_ask is None or new_ask>old_ask else old_ask_qty-new_ask_qty)
            self._book_valid[symbol]=True
            self._book_updates[symbol].append({"timestamp_ms":self._time_ms(item.get("timestamp")) or int(time.time()*1000),
                "bid_delta":float(bid_component+ask_component),"ask_delta":0.0,"checksum_valid":True})

    def _record_trade(self,t):
        symbol=t.get("symbol")
        if not symbol:return
        try:
            ts=self._time_ms(t.get("timestamp"));qty=float(t["qty"]);price=float(t["price"]);side=str(t["side"]).lower()
            if ts is None or qty<=0 or price<=0 or side not in ("buy","sell"):return
        except (KeyError,TypeError,ValueError,OverflowError):return
        raw_id=t.get("trade_id") or t.get("uid")
        trade_id=int(raw_id) if isinstance(raw_id,(Decimal,int)) else (str(raw_id) if raw_id is not None else None)
        key=str(trade_id) if trade_id is not None else f"{ts}:{price}:{qty}:{side}"
        with self._lock:
            seen=self._trade_seen[symbol]
            if key in seen:return
            seen.add(key);order=self._trade_seen_order[symbol];order.append(key)
            while len(order)>self.trade_limit*4:seen.discard(order.popleft())
            trade_type=str(t.get("type") or "fill").lower()
            self._trades[symbol].append({"timestamp_ms":ts,"time":ts,"trade_id":trade_id,
                "side":side,"type":trade_type,"qty":qty,"price":price})
            bucket=ts//30000*30000;bars=self._interval_bars[symbol];bar=bars.get(bucket)
            if bar is None:
                bars[bucket]={"time":bucket,"open":price,"high":price,"low":price,"close":price,
                    "volume":qty,"trades":1,"first_trade_ms":ts,"last_trade_ms":ts}
            else:
                bar["high"]=max(bar["high"],price);bar["low"]=min(bar["low"],price)
                bar["volume"]+=qty;bar["trades"]+=1
                if ts<bar["first_trade_ms"]:bar["first_trade_ms"]=ts;bar["open"]=price
                if ts>=bar["last_trade_ms"]:bar["last_trade_ms"]=ts;bar["close"]=price
            while len(bars)>4800:bars.pop(min(bars))

    def _refresh_status_locked(self):
        required=set(self._symbols)
        if not required:
            self.status="subscribed"
            return
        ready=all(required.issubset(self._subscribed.get(channel,set())) for channel in ("trade","book"))
        heartbeat_fresh=(self.last_heartbeat_ms is not None
            and 0 <= int(time.time()*1000)-self.last_heartbeat_ms <= 15000)
        if ready and heartbeat_fresh:
            self.status="connected"
        elif any(self._subscribed.get(channel) for channel in ("trade","book")):
            self.status="partially_subscribed" if not ready else "awaiting_heartbeat"
        elif self.status not in ("error","reconnecting","disconnected"):
            self.status="subscribing"

    def symbol_status(self,symbol):
        symbol=str(symbol).upper()
        with self._lock:
            errors=[self._subscription_errors.get((channel,symbol)) for channel in ("trade","book")]
            if any(errors):
                return "subscription_error"
            if any(symbol not in self._subscribed.get(channel,set()) for channel in ("trade","book")):
                return "subscription_pending"
            heartbeat_age=(int(time.time()*1000)-self.last_heartbeat_ms
                if self.last_heartbeat_ms is not None else None)
            if heartbeat_age is None or heartbeat_age < 0 or heartbeat_age > 15000:
                if self.status=="connected":
                    self.status="heartbeat_stale"
                return "disconnected"
            return "connected"

    def _on_message(self,ws,raw):
        try:
            msg=json.loads(raw,parse_float=Decimal,parse_int=Decimal)
            now_ms=int(time.time()*1000)
            method=msg.get("method")
            result=msg.get("result")
            # Unified WebSocket v2 puts success/error at the top level and
            # returns one acknowledgement per symbol inside result.
            if method in ("subscribe","unsubscribe") and isinstance(result,dict):
                channel=result.get("channel")
                symbol=result.get("symbol")
                success=msg.get("success",result.get("success"))
                if channel and symbol:
                    key=(str(channel),str(symbol).upper())
                    with self._lock:
                        if success is True:
                            if method=="subscribe":
                                self._subscribed[str(channel)].add(str(symbol).upper())
                                self._subscription_errors.pop(key,None)
                            else:
                                self._subscribed[str(channel)].discard(str(symbol).upper())
                            self.last_message_ms=now_ms
                        else:
                            error=str(msg.get("error") or result.get("error") or "subscription rejected")
                            self._subscription_errors[key]=error
                            self.last_error=f"{channel}:{symbol}:{error}"
                        self._refresh_status_locked()
                elif success is False:
                    self.last_error=str(msg.get("error") or result.get("error") or "subscription rejected")
                    self.status="subscription_error"
                return
            if msg.get("success") is False:
                self.last_error=str(msg.get("error") or "subscription rejected")
                self.status="subscription_error"
                return
            channel=msg.get("channel")
            if channel=="heartbeat":
                with self._lock:
                    self.last_heartbeat_ms=now_ms
                    self.last_message_ms=now_ms
                    self._refresh_status_locked()
                return
            data=msg.get("data") or []
            data=[data] if isinstance(data,dict) else data
            if channel=="trade":
                data=sorted(data,key=lambda x:self._time_ms(x.get("timestamp")) or 0)
                for item in data:self._record_trade(item)
            elif channel=="book":
                for item in data:self._apply_book(item,msg.get("type"))
            if channel in ("trade","book") and data:
                with self._lock:
                    self.last_message_ms=now_ms
                    self._refresh_status_locked()
        except Exception as exc:
            self.last_error=f"{type(exc).__name__}:{exc}"

    def _send_subscription(self,ws,method,channel,symbols):
        clean=[str(x).upper() for x in symbols if x]
        if not clean:return
        with self._lock:
            for symbol in clean:
                key=(str(channel),symbol)
                self._subscribed[str(channel)].discard(symbol)
                if method=="subscribe":
                    self._subscription_errors.pop(key,None)
            self._refresh_status_locked()
        for start in range(0,len(clean),50):
            params={"channel":channel,"asset_class":"derivatives","symbol":clean[start:start+50]}
            if method=="subscribe":params["snapshot"]=True
            if channel=="book":params["depth"]=self.book_depth
            ws.send(json.dumps({"method":method,"params":params}))
    def _connected(self):return bool(self._ws and self._ws.sock and self._ws.sock.connected)
    def _on_open(self,ws):
        with self._lock:
            self.status="subscribing"
            self.session_started_ms=int(time.time()*1000)
            self.last_heartbeat_ms=None
            self._subscribed.clear()
            self._subscription_errors.clear()
            self._books.clear()
            self._book_valid.clear()
            self._book_updates.clear()
            self._needs_book_resync.clear()
        for channel in ("trade","book"):self._send_subscription(ws,"subscribe",channel,self._symbols)
    def _on_error(self,ws,error):self.last_error=str(error);self.status="error"
    def _on_close(self,ws,code,msg):
        if not self._stop.is_set():self.status="disconnected"
    def _run(self):
        delay=1
        while not self._stop.is_set():
            try:
                self._ws=websocket.WebSocketApp(self.URL,on_open=self._on_open,on_message=self._on_message,
                    on_error=self._on_error,on_close=self._on_close)
                self._ws.run_forever(ping_interval=25,ping_timeout=10);delay=1
            except Exception as exc:self.last_error=f"{type(exc).__name__}:{exc}"
            if not self._stop.is_set():self.status="reconnecting";self._stop.wait(delay);delay=min(30,delay*2)
    def start(self,symbols):
        clean=sorted({str(x).upper() for x in symbols if x})
        if self._thread and self._thread.is_alive():
            old=set(self._symbols);new=set(clean)
            if old!=new and self._connected():
                for channel in ("trade","book"):
                    self._send_subscription(self._ws,"unsubscribe",channel,sorted(old-new))
                    self._send_subscription(self._ws,"subscribe",channel,sorted(new-old))
            elif old!=new and self._ws:
                try:self._ws.close()
                except Exception:pass
            self._symbols=clean
            with self._lock:self._refresh_status_locked()
            return
        self._symbols=clean;self._stop.clear()
        self._thread=threading.Thread(target=self._run,name="kraken-futures-stream",daemon=True);self._thread.start()

    def candles(self,symbol,resolution="1m",now_ms=None):
        widths={"30s":1,"1m":2,"5m":10,"15m":30}
        if resolution not in widths:return []
        now_ms=int(now_ms if now_ms is not None else time.time()*1000)
        with self._lock:
            raw=sorted(self._interval_bars.get(symbol,OrderedDict()).values(),key=lambda x:x["time"])
            session_started_ms=self.session_started_ms
        bars=[{k:v for k,v in x.items() if k not in ("first_trade_ms","last_trade_ms")} for x in raw]
        # A healthy subscribed stream guarantees that an absent trade bucket means
        # zero executions, not missing feed data. Expand only after this symbol's
        # first observed trade and only inside the current uninterrupted WS session.
        if bars and self.symbol_status(symbol)=="connected" and session_started_ms is not None:
            first_session_bucket=((int(session_started_ms)+29999)//30000)*30000
            bars=[x for x in bars if int(x["time"])>=first_session_bucket]
            if bars:
                by_time={int(x["time"]):x for x in bars}
                first_bucket=min(by_time)
                last_completed=(now_ms//30000)*30000-30000
                expanded=[]
                last_close=None
                for bucket in range(first_bucket,last_completed+1,30000):
                    row=by_time.get(bucket)
                    if row is not None:
                        last_close=float(row["close"])
                        expanded.append(row)
                    elif last_close is not None:
                        expanded.append({"time":bucket,"open":last_close,"high":last_close,
                            "low":last_close,"close":last_close,"volume":0.0,"trades":0,
                            "synthetic_no_trade_chunk":True})
                # Preserve a currently forming real-trade bucket; consumers exclude
                # incomplete intervals by timestamp before calculating features.
                current_bucket=(now_ms//30000)*30000
                if current_bucket in by_time:
                    expanded.append(by_time[current_bucket])
                bars=expanded
        if not bars:return []
        if resolution=="30s":return [{**x,"resolution":"30s"} for x in bars]
        width=widths[resolution]
        grouped={}
        for bar in bars:
            bucket=bar["time"]//(width*30000)*(width*30000);row=grouped.get(bucket)
            if row is None:grouped[bucket]={"time":bucket,"open":bar["open"],"high":bar["high"],
                "low":bar["low"],"close":bar["close"],"volume":bar["volume"],"trades":bar["trades"]}
            else:
                row["high"]=max(row["high"],bar["high"]);row["low"]=min(row["low"],bar["low"])
                row["close"]=bar["close"];row["volume"]+=bar["volume"];row["trades"]+=bar["trades"]
        return [{**v,"resolution":resolution} for _,v in sorted(grouped.items())]

    def apply(self,snapshot):
        with self._lock:
            trades=list(self._trades.get(snapshot.symbol,[]));updates=list(self._book_updates.get(snapshot.symbol,[]))
            book=self._books.get(snapshot.symbol);valid=self._book_valid.get(snapshot.symbol,False)
            resync=snapshot.symbol in self._needs_book_resync and self._connected()
            if resync:self._needs_book_resync.discard(snapshot.symbol)
        if resync:
            self._send_subscription(self._ws,"unsubscribe","book",[snapshot.symbol])
            self._send_subscription(self._ws,"subscribe","book",[snapshot.symbol])
        with self._lock:
            trade_subscribed=snapshot.symbol in self._subscribed.get("trade",set())
            book_subscribed=snapshot.symbol in self._subscribed.get("book",set())
        if trades:
            snapshot.trades=trades
            snapshot.source_status["trades"]="ok"
        else:
            snapshot.source_status["trades"]="subscribed_no_recent_trade" if trade_subscribed else "stream_pending"
        snapshot.source_status["trade_subscription"]="subscribed" if trade_subscribed else "pending"
        snapshot.source_status["book_subscription"]="subscribed" if book_subscribed else "pending"
        snapshot.book_updates=updates
        if book is not None and valid:
            bids=sorted(book["bids"].items(),reverse=True);asks=sorted(book["asks"].items())
            if bids and asks:
                snapshot.bid=float(bids[0][0]);snapshot.ask=float(asks[0][0])
                snapshot.bid_depth=sum(float(p*q) for p,q in bids);snapshot.ask_depth=sum(float(p*q) for p,q in asks)
                snapshot.source_status["orderbook"]="stream_ok_checksum_valid"
        else:snapshot.source_status["orderbook"]="stream_pending_or_checksum_invalid"
        for resolution in ("30s","1m","5m","15m"):
            live=self.candles(snapshot.symbol,resolution)
            if live:
                merged={c["time"]:c for c in snapshot.candles if c.get("resolution")==resolution}
                merged.update({c["time"]:c for c in live})
                snapshot.candles=[c for c in snapshot.candles if c.get("resolution")!=resolution]
                snapshot.candles.extend(merged.values())
        snapshot.source_status.update({"stream_status":self.symbol_status(snapshot.symbol),
            "stream_global_status":self.status,"stream_session_started_ms":self.session_started_ms,
            "book_generation":self._book_generation.get(snapshot.symbol,0),
            "stream_last_message_ms":self.last_message_ms,
            "stream_last_heartbeat_ms":self.last_heartbeat_ms,
            "stream_error":self.last_error,
            "stream_subscription_errors":{
                channel:self._subscription_errors.get((channel,snapshot.symbol))
                for channel in ("trade","book") if self._subscription_errors.get((channel,snapshot.symbol))
            }})
        return snapshot
    def close(self):
        self._stop.set()
        if self._ws:
            try:self._ws.close()
            except Exception:pass
        if self._thread and self._thread.is_alive():self._thread.join(timeout=3)
        self.status="stopped"
