import numpy as np, pandas as pd

def indicators(df):
    d = df.copy(); c = d["close"]
    for s in (20, 50, 200): d[f"ema{s}"] = c.ewm(span=s, adjust=False).mean()
    dl = c.diff(); up = dl.clip(lower=0).ewm(alpha=1/14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["mh"] = macd - macd.ewm(span=9, adjust=False).mean()
    pc = c.shift(); tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    return d

FEATS = ["r1", "r4", "r16", "r96", "d20", "d50", "d200", "slope20", "rsi", "mh", "atrp", "pos", "hs", "hc",
         "asia", "lon", "ny", "body", "uw", "lw", "sweep_hi", "sweep_lo"]

def features(df):
    """Every feature at row i uses only data up to row i (no look-ahead)."""
    d = indicators(df); c, a = d.close, d.atr; f = pd.DataFrame(index=d.index)
    for k in (1, 4, 16, 96): f[f"r{k}"] = c.pct_change(k) * 100
    for e in (20, 50, 200): f[f"d{e}"] = (c - d[f"ema{e}"]) / a
    f["slope20"] = (d.ema20 - d.ema20.shift(5)) / a
    f["rsi"] = d.rsi; f["mh"] = d.mh / a; f["atrp"] = a / c * 100
    lo, hi = d.low.rolling(96).min(), d.high.rolling(96).max(); f["pos"] = (c - lo) / (hi - lo)
    h = (d.t % 86400) / 3600
    f["hs"], f["hc"] = np.sin(h / 24 * 2 * np.pi), np.cos(h / 24 * 2 * np.pi)
    f["asia"], f["lon"], f["ny"] = (h < 9).astype(int), ((h >= 7) & (h < 16)).astype(int), ((h >= 12) & (h < 21)).astype(int)
    top, bot = np.maximum(d.open, c), np.minimum(d.open, c)
    f["body"], f["uw"], f["lw"] = (c - d.open) / a, (d.high - top) / a, (bot - d.low) / a
    ph, pl = d.high.rolling(48).max().shift(1), d.low.rolling(48).min().shift(1)
    f["sweep_hi"] = ((d.high > ph) & (c < ph)).astype(int).rolling(5).sum()
    f["sweep_lo"] = ((d.low < pl) & (c > pl)).astype(int).rolling(5).sum()
    return f[FEATS].replace([np.inf, -np.inf], np.nan)
