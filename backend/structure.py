import numpy as np

def swings(df, n=5):
    h, l = df.high.values, df.low.values; hi, lo = [], []
    for i in range(n, len(df) - n):
        if h[i] == h[i-n:i+n+1].max(): hi.append((i, float(h[i])))
        if l[i] == l[i-n:i+n+1].min(): lo.append((i, float(l[i])))
    return hi, lo

def _cluster(levels, tol):
    out = []
    for i, p in sorted(levels, key=lambda x: x[1]):
        if out and abs(p - out[-1]["price"]) <= tol:
            o = out[-1]; o["count"] += 1; o["price"] = (o["price"] * (o["count"] - 1) + p) / o["count"]; o["idx"] = max(o["idx"], i)
        else: out.append({"price": p, "count": 1, "idx": i})
    return out

def liquidity(df, hi, lo, atr, price, k=3):
    """Unswept swing highs above price (buy-side liquidity) and lows below (sell-side). Equal highs/lows = stronger pools."""
    tol = 0.25 * atr; H, L = df.high.values, df.low.values
    def ok_hi(x): seg = H[x["idx"] + 1:]; return x["price"] > price and (len(seg) == 0 or seg.max() <= x["price"] + 1e-9)
    def ok_lo(x): seg = L[x["idx"] + 1:]; return x["price"] < price and (len(seg) == 0 or seg.min() >= x["price"] - 1e-9)
    def fmt(x, kind): return {"price": round(x["price"], 2), "count": x["count"], "dist_atr": round(abs(x["price"] - price) / atr, 2),
                              "type": ("equal " if x["count"] > 1 else "swing ") + kind}
    buy = sorted([x for x in _cluster(hi, tol) if ok_hi(x)], key=lambda x: x["price"])[:k]
    sell = sorted([x for x in _cluster(lo, tol) if ok_lo(x)], key=lambda x: -x["price"])[:k]
    return {"buy_side": [fmt(x, "highs") for x in buy], "sell_side": [fmt(x, "lows") for x in sell]}

def sweeps(df, hi, lo, lookback=12):
    """Wick pierces a prior swing level and closes back inside = liquidity grab."""
    H, L, C, T = df.high.values, df.low.values, df.close.values, df.t.values; out = []
    for j in range(len(df) - lookback, len(df)):
        for i, p in hi:
            if i < j and j - i < 300 and H[j] > p and C[j] < p and H[i+1:j].max(initial=-1e18) <= p:
                out.append({"time": int(T[j]), "level": round(p, 2), "kind": "bearish", "bars_ago": len(df) - 1 - j}); break
        for i, p in lo:
            if i < j and j - i < 300 and L[j] < p and C[j] > p and L[i+1:j].min(initial=1e18) >= p:
                out.append({"time": int(T[j]), "level": round(p, 2), "kind": "bullish", "bars_ago": len(df) - 1 - j}); break
    return out

def pullback(price, hi, lo, trend):
    if not hi or not lo: return None
    (ih, ph), (il, pl) = hi[-1], lo[-1]; rng = ph - pl
    if rng <= 0: return None
    if trend == "up" and il < ih: r = (ph - price) / rng
    elif trend == "down" and ih < il: r = (price - pl) / rng
    else: return None
    state = "extension (no pullback yet)" if r < 0.2 else "healthy pullback" if r <= 0.7 else "deep retrace (trend at risk)" if r <= 1 else "trend broken"
    return {"retrace": round(float(r), 2), "state": state, "healthy": 0.2 <= r <= 0.7}

def horizons(df, minutes):
    c = df.close.values; a = float(df["atr"].iloc[-1]) if "atr" in df else float(np.std(np.diff(c)))
    out = []
    for name, mins in (("2 hours", 120), ("24 hours", 1440), ("2 weeks", 20160)):
        k = max(2, mins // minutes); partial = k > len(c) - 1; k = min(k, len(c) - 1)
        net = c[-1] - c[-1 - k]; z = net / (a * np.sqrt(k))
        out.append({"window": name, "change_pct": round(float(net / c[-1 - k] * 100), 2), "z": round(float(z), 2),
                    "direction": "up" if z > 1 else "down" if z < -1 else "range", "partial": partial})
    return out
