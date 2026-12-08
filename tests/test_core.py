import os, tempfile
os.environ["DATA_DIR"] = tempfile.mkdtemp(); os.environ["PROVIDER"] = "synthetic"
import numpy as np, pandas as pd
from backend import data, features as F, structure as S, model as M, engine as E, sessions

def df(n=3000): return data.synthetic("15m").iloc[:n].reset_index(drop=True)

def test_no_lookahead():
    d = df(); a = F.features(d.iloc[:1500]).iloc[-1]; b = F.features(d.iloc[:1800]).iloc[1499]
    assert np.allclose(a.values, b.values, equal_nan=True)
def test_label_triple_barrier():
    d = pd.DataFrame({"close": [100, 100, 100, 100.], "high": [100, 101, 110, 100], "low": [100, 99.5, 99, 100]})
    y = M.label(d, pd.Series([2.0] * 4), 1.5, 3); assert y[0] == 1.0
def test_swings_and_liquidity():
    r = np.random.default_rng(0).normal(0, .1, 40)
    d = pd.DataFrame({"t": range(40), "high": 10 + r, "low": 5 + r, "close": [7.]*40}); d.loc[10, "high"] = 12; d.loc[25, "low"] = 3
    hi, lo = S.swings(d); assert (10, 12.0) in hi and (25, 3.0) in lo
    liq = S.liquidity(d, hi, lo, 1.0, 8.0, k=20)
    assert 12.0 in [x["price"] for x in liq["buy_side"]] and 3.0 in [x["price"] for x in liq["sell_side"]]
def test_sweep_detected():
    r = np.random.default_rng(1).normal(0, .1, 40)
    d = pd.DataFrame({"t": range(40), "high": 10 + r, "low": 5 + r, "close": [7.]*40}); d.loc[10, "high"] = 12
    d.loc[35, ["high", "close"]] = [13, 11]; hi, lo = S.swings(d.iloc[:30]); sw = S.sweeps(d, hi, lo)
    assert any(s["kind"] == "bearish" for s in sw)
def test_sessions():
    import datetime as dt
    assert "overlap" in sessions.label(dt.datetime(2026, 1, 5, 13, 0, tzinfo=dt.timezone.utc))["label"]
def test_train_and_engine_end_to_end():
    d = df(3500); m = M.Model(); r = m.train(d); assert r["ok"] and 0 <= m.weight() <= 1
    a = E.analyze(d, m, "15m", "SIMULATED")
    assert a["side"] in ("BUY", "SELL", "WAIT") and len(a["horizons"]) == 3 and a["liquidity"] and a["reasons"]
    if a["plan"]: p = a["plan"]; assert p["rr1"] >= 1.0 and (p["stop"] < p["entry"] < p["tp1"] or p["stop"] > p["entry"] > p["tp1"])
    t = E.trade_check(d, m, "15m", "SIMULATED", "BUY", a["price"] - 5); assert t["advice"] in ("HOLD", "TIGHTEN STOP", "EXIT")
def test_signal_tracking():
    from backend import store; d = df(300); store.add_signal(int(d.t.iloc[100]), "BUY", 3600, 3590, 3610, 2.0, .6)
    E.track(d, {"side": "WAIT", "closed_t": 0}); s = store.signals(limit=5)[0]; assert s["status"] in ("win", "loss", "open", "expired")
