import json, urllib.request, urllib.parse, time
import numpy as np, pandas as pd
from . import config as cfg

def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r: return json.loads(r.read())

def yahoo(symbol, interval):
    rng = {"5m": "60d", "15m": "60d", "1h": "365d"}[interval]
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?interval={interval}&range={rng}"
    last_err = None
    for _ in range(3):
        try:
            j = _get(url)
            r = j["chart"]["result"][0]; q = r["indicators"]["quote"][0]
            df = pd.DataFrame({"t": r["timestamp"], "open": q["open"], "high": q["high"], "low": q["low"],
                               "close": q["close"], "volume": q["volume"]}).dropna(subset=["open", "high", "low", "close"])
            df["volume"] = df["volume"].fillna(0); return df
        except Exception as e:
            last_err = e; continue
    raise last_err if last_err else RuntimeError("yahoo fetch failed")

def binance(symbol, interval, n=1000):
    rows, end = [], None
    tries = 0
    while len(rows) < n and tries < 3:
        tries += 1
        try:
            b = _get(f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval={interval}&limit=1000" + (f"&endTime={end}" if end else ""))
        except Exception:
            continue
        if not b: break
        rows = b + rows; end = b[0][0] - 1
        if len(b) < 1000: break
    df = pd.DataFrame(rows).iloc[:, :6]; df.columns = ["t", "open", "high", "low", "close", "volume"]
    df["t"] = df["t"] // 1000
    return df.astype({c: float for c in ["open", "high", "low", "close", "volume"]})

def synthetic(interval):
    """Deterministic, clearly-labelled simulated market (regime drifts + session volatility)."""
    m = cfg.MINUTES[interval] * 60; anchor = 1761955200  # 2025-11-01 00:00 UTC
    n = int((time.time() - anchor) // m); rng = np.random.default_rng(42)
    t = anchor + np.arange(n) * m; hour = (t % 86400) / 3600
    vol = 0.9 + 1.4 * ((hour >= 7) & (hour < 21)) + 0.8 * ((hour >= 12) & (hour < 16))
    reg = np.repeat(rng.normal(0, 0.12, n // 160 + 1), 160)[:n]
    ret = (reg + rng.normal(0, 1, n) * vol * 0.45) * (m / 900) ** 0.5
    c = 3600 + np.cumsum(ret); o = np.r_[c[0], c[:-1]]
    wick = np.abs(rng.normal(0, 0.35, (n, 2))) * vol[:, None]
    return pd.DataFrame({"t": t, "open": o, "high": np.maximum(o, c) + wick[:, 0], "low": np.minimum(o, c) - wick[:, 1],
                         "close": c, "volume": rng.integers(100, 1000, n).astype(float)})

def fetch():
    """Returns (DataFrame, source_label). Tries the configured provider, then fallbacks."""
    order = {"yahoo": ["yahoo", "binance"], "binance": ["binance", "yahoo"], "synthetic": []}[cfg.PROVIDER]
    for p in order:
        try:
            if p == "yahoo": return yahoo(cfg.SYMBOL, cfg.INTERVAL), f"Yahoo {cfg.SYMBOL}"
            return binance(cfg.BINANCE_SYMBOL, cfg.INTERVAL), f"Binance {cfg.BINANCE_SYMBOL}"
        except Exception: continue
    if cfg.PROVIDER == "synthetic" or cfg.ALLOW_SYNTHETIC: return synthetic(cfg.INTERVAL), "SIMULATED"
    raise RuntimeError("No live data feed reachable")
