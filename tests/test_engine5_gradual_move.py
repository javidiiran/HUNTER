from app.engine5_gradual_move import GradualMoveEngine
from app.models import MarketSnapshot

def test_gradual_path_features_and_no_fake_probability():
    candles=[]
    for i in range(37):
        p=100+i*0.1
        candles.append({"time":i*300000,"open":p,"high":p+0.1,"low":p-0.1,"close":p,"volume":100,"resolution":"5m"})
    result=GradualMoveEngine().evaluate(MarketSnapshot("PF_TESTUSD",37*300000,candles=candles))
    assert result.status=="ready" and result.values["efficiency_ratio"]>0.9
    assert result.values["probability_up_10pct"] is None
    assert result.values["evaluation_horizons_hours"]==(3,6,12)
    assert result.values["path_metrics"]["6h"] is None
    assert result.values["path_metrics"]["12h"] is None



def test_gradual_move_rejects_gapped_five_minute_path():
    candles = []
    for i in range(37):
        if i == 18:
            continue
        price = 100 + i * 0.1
        candles.append({
            "time": i * 300000, "open": price, "high": price + 0.1,
            "low": price - 0.1, "close": price, "volume": 100,
            "resolution": "5m",
        })
    result = GradualMoveEngine().evaluate(
        MarketSnapshot("PF_GAPPED", 37 * 300000, candles=candles)
    )
    assert result.status == "warming_up"
    assert result.values["path_metrics"]["3h"] is None


def test_gradual_move_rejects_stale_last_five_minute_bar():
    candles = []
    for i in range(37):
        price = 100 + i * 0.1
        candles.append({
            "time": i * 300000, "open": price, "high": price + 0.1,
            "low": price - 0.1, "close": price, "volume": 100,
            "resolution": "5m",
        })
    result = GradualMoveEngine().evaluate(
        MarketSnapshot("PF_STALE", 38 * 300000, candles=candles)
    )
    assert result.status == "warming_up"
    assert result.values["path_metrics"]["3h"] is None
  


def test_bullish_retracement_is_normalized_from_the_prior_peak():
    bars = [
        {"time": i * 300000, "close": price}
        for i, price in enumerate((100.0, 110.0, 105.0))
    ]
    metrics = GradualMoveEngine._path(bars)
    assert round(metrics["retracement_fraction"], 6) == round(1 - 105 / 110, 6)
