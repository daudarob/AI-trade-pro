import urllib.request, urllib.parse, json
import numpy as np
import pandas as pd


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def _series(symbol, interval="1h", range_="5d"):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           f"{urllib.parse.quote(symbol)}?interval={interval}&range={range_}")
    j = _get(url)
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({"t": r["timestamp"], "close": q["close"]}).dropna(subset=["close"])
    return df.sort_values("t").reset_index(drop=True)


def fetch_flow(symbols=None):
    """Fetch global flow context for gold: USD (DXY), 10Y yield, risk (VIX/SPX).

    Returns {symbol: {"price", "chg_1h", "chg_24h", "chg_5d", "bars"}} or None per symbol on failure.
    """
    symbols = symbols or ["DX-Y.NYB", "^TNX", "^VIX", "^GSPC"]
    out = {}
    for sym in symbols:
        try:
            df = _series(sym)
            if len(df) < 2:
                out[sym] = None
                continue
            c = df.close.values.astype(float)
            now = float(c[-1])
            chg_1h = float((c[-1] - c[-2]) / c[-2] * 100) if len(c) >= 2 else 0.0
            chg_24h = float((c[-1] - c[-25]) / c[-25] * 100) if len(c) >= 25 else 0.0
            chg_5d = float((c[-1] - c[0]) / c[0] * 100) if len(c) >= 2 else 0.0
            out[sym] = {"price": round(now, 4), "chg_1h": round(chg_1h, 2),
                        "chg_24h": round(chg_24h, 2), "chg_5d": round(chg_5d, 2),
                        "bars": int(len(df))}
        except Exception:
            out[sym] = None
    return out


def gold_flow_score(flow):
    """Combine DXY + yields + risk into a gold flow score: -1 (strongly bearish gold) to +1 (bullish).

    Gold drivers: USD strength & rising yields = bearish gold; USD weakness & falling yields = bullish.
    """
    dxy = flow.get("DX-Y.NYB") or {}
    tnx = flow.get("^TNX") or {}
    vix = flow.get("^VIX") or {}
    score = 0.0
    parts = []
    c = float(dxy.get("chg_24h", 0) or 0)
    if c > 0.4:
        score -= 0.5
        parts.append(f"DXY +{c:.2f}% (USD strong -> bearish gold)")
    elif c > 0.15:
        score -= 0.25
        parts.append(f"DXY +{c:.2f}% (USD firm)")
    elif c < -0.4:
        score += 0.5
        parts.append(f"DXY {c:.2f}% (USD weak -> bullish gold)")
    elif c < -0.15:
        score += 0.25
        parts.append(f"DXY {c:.2f}% (USD soft)")
    y = float(tnx.get("chg_24h", 0) or 0)
    if y > 0.6:
        score -= 0.5
        parts.append(f"10Y yield +{y:.2f}% (bearish gold)")
    elif y > 0.2:
        score -= 0.25
        parts.append(f"10Y yield +{y:.2f}%")
    elif y < -0.6:
        score += 0.5
        parts.append(f"10Y yield {y:.2f}% (bullish gold)")
    elif y < -0.2:
        score += 0.25
        parts.append(f"10Y yield {y:.2f}%")
    v = float(vix.get("chg_24h", 0) or 0)
    if v > 2:
        score += 0.2
        parts.append(f"VIX +{v:.2f}% (risk-off, some haven support)")
    elif v < -2:
        score -= 0.2
        parts.append(f"VIX {v:.2f}% (risk-on)")
    return float(np.clip(score, -1, 1)), parts
