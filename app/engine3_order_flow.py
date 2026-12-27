"""Engine 3: taker flow, rolling VPIN and de-duplicated session CVD."""
from collections import deque
from statistics import median
from app.models import EngineResult

class OrderFlowEngine:
    def __init__(self,bucket_count=50,dedupe_limit=20000):
        self.bucket_count=max(10,int(bucket_count)); self.dedupe_limit=max(1000,int(dedupe_limit))
        self._cvd={}; self._seen={}; self._seen_order={}; self._vpin_state={}
        self._vpin_history={}; self._flow_baselines={}
        self._book_baselines={}; self._price_baselines={}

    def restore_baseline(self, symbol, rows):
        """Warm per-contract taker-flow history from the persisted rolling checkpoint."""
        state = self._flow_baselines.setdefault(symbol, {
            "cvd_imbalance": deque(maxlen=240), "log_buy_sell_ratio": deque(maxlen=240)
        })
        if state["cvd_imbalance"] or state["log_buy_sell_ratio"]:
            return 0
        import math
        restored = 0
        for row in rows or []:
            imbalance = row.get("notional_imbalance")
            ratio = row.get("buy_sell_ratio")
            if isinstance(imbalance, (int, float)):
                state["cvd_imbalance"].append(float(imbalance))
                restored += 1
            if isinstance(ratio, (int, float)) and ratio > 0:
                state["log_buy_sell_ratio"].append(math.log(max(1e-6, min(1e6, float(ratio)))))
        return restored

    def evaluate(self,snapshot):
        trades=sorted(snapshot.trades or [],key=lambda x:x.get("timestamp_ms",0))
        buy=sell=buy_value=sell_value=liq_buy=liq_sell=0.0
        valid=[]; total_trade_qty=0.0; new_cvd_delta=0.0; new_count=0; new_valid=[]
        seen=self._seen.setdefault(snapshot.symbol,set())
        order=self._seen_order.setdefault(snapshot.symbol,deque())
        cutoff_ms = int(snapshot.timestamp_ms) - 60000
        for t in trades:
            try:
                qty=float(t["qty"]); price=float(t["price"]); side=str(t["side"]).lower()
                kind=str(t.get("type","fill")).lower()
                trade_ts=int(t.get("timestamp_ms", t.get("time", 0)))
            except (KeyError,TypeError,ValueError): continue
            if qty<=0 or price<=0 or side not in ("buy","sell"): continue
            value=qty*price
            # Current flow is a true rolling 60-second window, not the entire
            # 5,000-trade socket buffer. Old unseen trades still seed VPIN/CVD once.
            if cutoff_ms <= trade_ts <= int(snapshot.timestamp_ms) + 5000:
                valid.append((qty,side)); total_trade_qty+=qty
                if side=="buy":
                    buy+=qty; buy_value+=value
                    if kind=="liquidation": liq_buy+=value
                else:
                    sell+=qty; sell_value+=value
                    if kind=="liquidation": liq_sell+=value
            ident=t.get("trade_id")
            key=(str(ident) if ident is not None else f'{t.get("timestamp_ms")}:{price}:{qty}:{side}')
            if key not in seen:
                seen.add(key); order.append(key); new_count+=1
                new_cvd_delta += value if side=="buy" else -value
                new_valid.append((qty, side))
                while len(order)>self.dedupe_limit: seen.discard(order.popleft())
        total=buy+sell; notional=buy_value+sell_value
        imbalance=(buy-sell)/total if total else None
        value_imbalance=(buy_value-sell_value)/notional if notional else None
        buy_sell_ratio=(buy_value / sell_value) if sell_value > 0 else (None if buy_value <= 0 else 10.0)
        flow_state=self._flow_baselines.setdefault(snapshot.symbol, {
            "cvd_imbalance": deque(maxlen=240), "log_buy_sell_ratio": deque(maxlen=240)
        })
        def robust_z(value, history):
            prior=list(history)
            if value is None or len(prior)<20:
                return None
            center=median(prior); mad=median([abs(x-center) for x in prior])
            # A flat but valid baseline still needs a finite noise floor; otherwise
            # the first real deviation would be reported as unavailable forever.
            scale=max(1.4826*mad, 0.05)
            return (float(value)-center)/scale
        cvd_imbalance=value_imbalance
        log_ratio=__import__("math").log(max(1e-6,min(1e6,buy_sell_ratio))) if buy_sell_ratio is not None else None
        cvd_imbalance_robust_z=robust_z(cvd_imbalance,flow_state["cvd_imbalance"])
        buy_sell_ratio_robust_z=robust_z(log_ratio,flow_state["log_buy_sell_ratio"])
        if cvd_imbalance is not None: flow_state["cvd_imbalance"].append(float(cvd_imbalance))
        if log_ratio is not None: flow_state["log_buy_sell_ratio"].append(float(log_ratio))
        cvd_delta=new_cvd_delta if new_count else None
        if cvd_delta is not None: self._cvd[snapshot.symbol]=self._cvd.get(snapshot.symbol,0.0)+cvd_delta
        cvd=self._cvd.get(snapshot.symbol)
        # VPIN uses persistent, equal-volume buckets over newly observed trades.
        # Bucket volume is initialized once per symbol from the first available trade buffer,
        # then remains fixed so bucket boundaries do not slide on every scan.
        state = self._vpin_state.get(snapshot.symbol)
        if state is None:
            state = {"bucket_volume": None, "used": 0.0, "buy": 0.0, "sell": 0.0,
                     "pending": [], "buckets": deque(maxlen=self.bucket_count)}
            self._vpin_state[snapshot.symbol] = state
        if state["bucket_volume"] is None:
            state["pending"].extend(new_valid)
            # Do not freeze an unstable bucket size from a handful of startup trades.
            if len(valid) >= max(100, self.bucket_count * 2):
                initial_volume = sum(qty for qty, _ in valid)
                state["bucket_volume"] = initial_volume / self.bucket_count if initial_volume > 0 else None
            pending = state["pending"] if state["bucket_volume"] else []
            if state["bucket_volume"]:
                state["pending"] = []
        else:
            pending = new_valid
        bucket_size = state["bucket_volume"]
        if bucket_size and bucket_size > 0:
            for qty, side in pending:
                remaining = qty
                while remaining > 1e-12:
                    take = min(remaining, bucket_size - state["used"])
                    if side == "buy": state["buy"] += take
                    else: state["sell"] += take
                    state["used"] += take
                    remaining -= take
                    if state["used"] >= bucket_size - 1e-10:
                        state["buckets"].append(abs(state["buy"] - state["sell"]) / bucket_size)
                        state["used"] = state["buy"] = state["sell"] = 0.0
        buckets = list(state["buckets"])
        vpin = sum(buckets) / len(buckets) if len(buckets) >= max(5, self.bucket_count // 2) else None
        vpin_history = self._vpin_history.setdefault(snapshot.symbol, deque(maxlen=240))
        prior_vpin = list(vpin_history)
        vpin_robust_z = None
        vpin_change_5scans = None
        if vpin is not None and len(prior_vpin) >= 10:
            center = median(prior_vpin)
            mad = median([abs(x - center) for x in prior_vpin])
            scale = 1.4826 * mad
            if scale > 1e-12:
                vpin_robust_z = (vpin - center) / scale
            elif abs(vpin - center) > 1e-12:
                vpin_robust_z = None
            else:
                vpin_robust_z = 0.0
            if len(prior_vpin) >= 5:
                vpin_change_5scans = vpin - prior_vpin[-5]
        if vpin is not None:
            vpin_history.append(vpin)
        live_book_valid = snapshot.source_status.get("orderbook") == "stream_ok_checksum_valid"
        valid_updates=[
            u for u in (snapshot.book_updates if live_book_valid else [])
            if u.get("checksum_valid") is True
            and isinstance(u.get("timestamp_ms"), (int, float))
            and snapshot.timestamp_ms - 60000 <= int(u["timestamp_ms"]) <= snapshot.timestamp_ms + 5000
        ]
        ofi=sum(float(u.get("bid_delta",0))-float(u.get("ask_delta",0)) for u in valid_updates) if valid_updates else None

        # L2 liquidity features are derived only from checksum-valid live book depth.
        # Depth changes are short-window proxies, not proof of spoofing or intent.
        # Directional L2 features must come from the checksum-valid live stream,
        # never from the unsequenced REST bootstrap snapshot.
        bid_depth = (snapshot.bid_depth if live_book_valid
                     and isinstance(snapshot.bid_depth, (int, float)) and snapshot.bid_depth > 0 else None)
        ask_depth = (snapshot.ask_depth if live_book_valid
                     and isinstance(snapshot.ask_depth, (int, float)) and snapshot.ask_depth > 0 else None)
        depth_total = (float(bid_depth) + float(ask_depth)) if bid_depth is not None and ask_depth is not None else 0.0
        book_imbalance = ((float(bid_depth) - float(ask_depth)) / depth_total
                          if depth_total > 0 else None)
        if not live_book_valid:
            self._book_baselines.pop(snapshot.symbol, None)
        book_state = self._book_baselines.get(snapshot.symbol)
        session_started_ms = snapshot.source_status.get("stream_session_started_ms")
        book_generation = snapshot.source_status.get("book_generation")
        if (book_state and isinstance(session_started_ms, (int, float))
                and book_state.get("timestamp_ms", 0) < int(session_started_ms)):
            book_state = None
        if (book_state and isinstance(book_generation, (int, float))
                and book_state.get("book_generation") != int(book_generation)):
            book_state = None
        bid_depth_change = ask_depth_change = None
        if book_state and bid_depth is not None and ask_depth is not None:
            old_bid, old_ask = book_state["bid_depth"], book_state["ask_depth"]
            if old_bid > 0 and old_ask > 0:
                bid_depth_change = (float(bid_depth) - old_bid) / old_bid
                ask_depth_change = (float(ask_depth) - old_ask) / old_ask
        if bid_depth is not None and ask_depth is not None:
            self._book_baselines[snapshot.symbol] = {
                "bid_depth": float(bid_depth), "ask_depth": float(ask_depth),
                "timestamp_ms": int(snapshot.timestamp_ms),
                "book_generation": int(book_generation) if isinstance(book_generation, (int, float)) else None,
            }

        previous_price = self._price_baselines.get(snapshot.symbol)
        price_change = None
        if (previous_price and isinstance(snapshot.price, (int, float))
                and snapshot.price > 0 and previous_price["price"] > 0):
            price_change = float(snapshot.price) / previous_price["price"] - 1.0
        if isinstance(snapshot.price, (int, float)) and snapshot.price > 0:
            self._price_baselines[snapshot.symbol] = {
                "price": float(snapshot.price), "timestamp_ms": int(snapshot.timestamp_ms)
            }

        sell_pressure_absorption = None
        buy_pressure_absorption = None
        if total > 0 and price_change is not None:
            sell_share = sell / total
            buy_share = buy / total
            if sell_share >= 0.60 and price_change >= -0.001:
                sell_pressure_absorption = min(1.0, sell_share * (1.0 + max(0.0, price_change) / 0.003))
            if buy_share >= 0.60 and price_change <= 0.001:
                buy_pressure_absorption = min(1.0, buy_share * (1.0 + max(0.0, -price_change) / 0.003))

        return EngineResult("order_flow",snapshot.symbol,snapshot.timestamp_ms,"ready" if valid else "awaiting_trade_stream",
            {"aggressive_buy_qty":buy if valid else None,"aggressive_sell_qty":sell if valid else None,
             "buy_notional":buy_value if valid else None,"sell_notional":sell_value if valid else None,
             "trade_imbalance":imbalance,"notional_imbalance":value_imbalance,
             "buy_sell_notional_ratio":buy_sell_ratio,
             "cvd_imbalance_robust_z":cvd_imbalance_robust_z,
             "buy_sell_ratio_robust_z":buy_sell_ratio_robust_z,
             "flow_baseline_samples":len(flow_state["cvd_imbalance"]),
             "flow_window_seconds":60,
             "cvd_delta":cvd_delta,"cvd_session":cvd,"new_cvd_trades":new_count,
             "vpin":vpin,"vpin_robust_z":vpin_robust_z,"vpin_change_5scans":vpin_change_5scans,
             "vpin_history_samples":len(prior_vpin),"vpin_buckets":len(buckets),
             "vpin_bucket_volume":bucket_size if bucket_size else None,"ofi":ofi,
             "order_book_imbalance":book_imbalance,
             "bid_depth_change_fraction":bid_depth_change,
             "ask_depth_change_fraction":ask_depth_change,
             "sell_pressure_absorption_proxy":sell_pressure_absorption,
             "buy_pressure_absorption_proxy":buy_pressure_absorption,
             "book_depth_baseline_timestamp_ms":book_state.get("timestamp_ms") if book_state else None,
             "price_change_since_previous_scan":price_change,
             "liquidation_buy_notional":liq_buy if liq_buy else None,
             "liquidation_sell_notional":liq_sell if liq_sell else None},
            ["VPIN uses equal-volume buckets over the current rolling trade buffer; it is a toxicity feature, not a directional forecast.",
             "CVD counts each trade ID once per process; restart resets the in-memory session accumulator.",
             "OFI is emitted only from checksum-valid incremental L2 updates."])
