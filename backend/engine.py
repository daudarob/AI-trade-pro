import datetime as dt, numpy as np
from . import config as cfg, store, sessions, flow
from .features import indicators, features
from .structure import swings, liquidity, sweeps, pullback, horizons

def _trend(r):
    if r.ema20 > r.ema50 > r.ema200 and r.close > r.ema50: return "up"
    if r.ema20 < r.ema50 < r.ema200 and r.close < r.ema50: return "down"
    return "mixed"

def _plan(side, price, atr, lo, hi, liq):
    if side == "BUY":
        c = [p for _, p in lo if 0.8 * atr <= price - p <= 3 * atr]
        sl = (max(c) if c else price - 1.5 * atr) - 0.25 * atr; risk = price - sl
        pools = [x["price"] for x in liq["buy_side"] if x["price"] - price >= 1.2 * risk]
        tp1 = pools[0] if pools else price + 1.5 * risk; tp2 = pools[1] if len(pools) > 1 else max(price + 3 * risk, tp1 + risk)
    else:
        c = [p for _, p in hi if 0.8 * atr <= p - price <= 3 * atr]
        sl = (min(c) if c else price + 1.5 * atr) + 0.25 * atr; risk = sl - price
        pools = [x["price"] for x in liq["sell_side"] if price - x["price"] >= 1.2 * risk]
        tp1 = pools[0] if pools else price - 1.5 * risk; tp2 = pools[1] if len(pools) > 1 else min(price - 3 * risk, tp1 - risk)
    return {"side": side, "entry": round(price, 2), "stop": round(sl, 2), "tp1": round(tp1, 2), "tp2": round(tp2, 2),
            "risk": round(risk, 2), "rr1": round(abs(tp1 - price) / risk, 2), "rr2": round(abs(tp2 - price) / risk, 2)}

def analyze(df, mdl, interval, source, flow_ctx=None):
    m = cfg.MINUTES[interval]; d = df.iloc[:-1].reset_index(drop=True)  # closed candles only
    base = {"source": source, "interval": interval, "session": sessions.label()}
    fscore = 0.0
    fparts = []
    if flow_ctx:
        fscore, fparts = flow.gold_flow_score(flow_ctx)
    if len(d) < 260: return {**base, "side": "WAIT", "error": f"Collecting data ({len(d)}/260 candles)", "reasons": [], "model": mdl.meta}
    ind = indicators(d); r, p = ind.iloc[-1], ind.iloc[-2]; atr, price = float(r.atr), float(r.close)
    dd = ind.tail(600).reset_index(drop=True); hi, lo = swings(dd); liq = liquidity(dd, hi, lo, atr, price)
    sw = sweeps(dd, hi, lo); hz = horizons(ind.tail(2000), m); tr = _trend(r); pb = pullback(price, hi, lo, tr)
    s, why = 0.0, []
    if tr == "up": s += 2; why.append("Trend UP: EMA20 > EMA50 > EMA200, price above EMA50")
    elif tr == "down": s -= 2; why.append("Trend DOWN: EMA20 < EMA50 < EMA200, price below EMA50")
    else: why.append("Trend mixed: no clean EMA alignment")
    for h, w in zip(hz, (0.5, 1, 1)):
        if h["direction"] != "range":
            s += w * (1 if h["direction"] == "up" else -1); why.append(f"{h['window']}: {h['direction']} ({h['change_pct']:+.2f}%)")
    if pb:
        if pb["healthy"]: s += (1 if tr == "up" else -1); why.append(f"Healthy pullback ({pb['retrace']:.0%} retrace): continuation zone")
        elif pb["retrace"] > 0.7: s += (-1 if tr == "up" else 1) * 0.5; why.append(f"Retrace {pb['retrace']:.0%}: trend weakening")
    recent = [x for x in sw if x["bars_ago"] <= 6]
    if recent:
        x = recent[-1]; s += 2 if x["kind"] == "bullish" else -2
        why.append(f"{x['kind'].title()} liquidity sweep of {x['level']} {x['bars_ago']} candles ago")
    if 55 < r.rsi < 72: s += .5
    elif 28 < r.rsi < 45: s -= .5
    if r.rsi > 75: s -= .5; why.append(f"RSI {r.rsi:.0f}: overbought, exhaustion risk")
    if r.rsi < 25: s += .5; why.append(f"RSI {r.rsi:.0f}: oversold, bounce risk")
    s += .5 if (r.mh > 0 and r.mh > p.mh) else -.5 if (r.mh < 0 and r.mh < p.mh) else 0
    # Global flow overlay: USD strength / rising yields = bearish gold; suppress counter-flow buys.
    fs = fscore * 1.5  # weight flow into the rule score
    s += fs
    if fparts:
        why.append("Global flow: " + "; ".join(fparts))
    rule = float(np.clip(s / 6.5, -1, 1)); act = base["session"]["active"]
    if not act: rule *= .8; why.append("Off-hours: thin liquidity, signal discounted")
    elif len(act) > 1: rule *= 1.1
    f = features(d).iloc[-1]; pu = mdl.prob_up(f); w = mdl.weight()
    if pu is not None and w > 0: comb = (0.65 * rule + 0.35 * w * (2 * pu - 1)) / (0.65 + 0.35 * w)
    else: comb = rule
    if pu is not None: why.append(f"ML: {pu:.0%} chance of +{cfg.LABEL_ATR} ATR before -{cfg.LABEL_ATR} ATR (trust {w:.0%})")
    side = "BUY" if comb > .35 else "SELL" if comb < -.35 else "WAIT"
    if side == "WAIT": why.append("No clear confirmation: wait")
    # Regime override: strong global flow against the signal -> suppress it.
    if side == "BUY" and fscore <= -0.6:
        side = "WAIT"
        why.append("Global flow strongly bearish (USD/yields up) - suppressing BUY signal")
    elif side == "SELL" and fscore >= 0.6:
        side = "WAIT"
        why.append("Global flow strongly bullish - suppressing SELL signal")
    plan = _plan(side, price, atr, lo, hi, liq) if side != "WAIT" else None
    sh = [q for _, q in hi if q > price]; sl_ = [q for _, q in lo if q < price]
    hrs = (ind.high - ind.low).groupby(((ind.t % 86400) // 3600)).mean(); nowh = dt.datetime.now(dt.timezone.utc).hour
    vr = float(hrs.get(nowh, hrs.mean()) / (ind.high - ind.low).mean())
    return {**base, "side": side, "confidence": round(abs(comb) * 100), "score": round(comb, 2), "price": round(price, 2),
            "atr": round(atr, 2), "trend": tr, "horizons": hz, "pullback": pb, "sweeps": sweeps_out(sw), "liquidity": liq, "plan": plan,
            "triggers": {"buy_above": round(min(sh), 2) if sh else None, "sell_below": round(max(sl_), 2) if sl_ else None},
            "flow_score": round(fscore, 2), "flow": flow_ctx,
            "typical_range_24c": round(atr * np.sqrt(24), 2), "volatility_now": "high" if vr > 1.2 else "low" if vr < .8 else "normal",
            "ml_prob_up": pu, "model": mdl.meta, "reasons": why, "as_of": int(d.t.iloc[-1]), "closed_t": int(d.t.iloc[-1])}

def sweeps_out(sw): return sw[-3:]

def trade_check(df, mdl, interval, source, side, entry):
    a = analyze(df, mdl, interval, source)
    if a.get("error"): return a
    price, atr = a["price"], a["atr"]; sgn = 1 if side == "BUY" else -1; pnl = (price - entry) * sgn; pr = pnl / atr
    d = indicators(df.iloc[:-1]); r, p = d.iloc[-1], d.iloc[-2]; why = []
    rev = (r.close < r.ema20 and r.mh < p.mh and r.rsi < 50) if side == "BUY" else (r.close > r.ema20 and r.mh > p.mh and r.rsi > 50)
    against = [x for x in a["sweeps"] if x["bars_ago"] <= 4 and x["kind"] == ("bearish" if side == "BUY" else "bullish")]
    opp = (a["side"] == ("SELL" if side == "BUY" else "BUY")) and a["confidence"] >= 40
    if rev: why.append("Momentum reversal: price lost EMA20 against your trade with fading MACD")
    if against: why.append("Liquidity sweep against your direction")
    if opp: why.append(f"Engine now signals {a['side']} ({a['confidence']}%)")
    trail = price - sgn * 1.5 * atr
    if pr >= 1: trail = max(trail, entry) if side == "BUY" else min(trail, entry)
    adv = "EXIT" if (rev and (against or opp)) or (opp and against) else "TIGHTEN STOP" if rev or against or opp else "HOLD"
    if adv == "HOLD": why.append("Trend structure intact: let it run, trail the stop")
    tgt = (a["liquidity"]["buy_side"] if side == "BUY" else a["liquidity"]["sell_side"])
    return {"advice": adv, "price": price, "pnl": round(pnl, 2), "pnl_atr": round(pr, 2), "suggested_stop": round(trail, 2),
            "next_target": tgt[0]["price"] if tgt else None, "reasons": why}

def track(df, a):
    """Record the engine's signals and grade them against what the market actually did (live track record)."""
    if a.get("error") or df is None or len(df) < 3: return
    for s in store.signals("open", 50):
        seg = df[df.t > s["t"]].head(48); res = None
        for x in seg.itertuples():
            sl_hit = x.low <= s["sl"] if s["side"] == "BUY" else x.high >= s["sl"]
            tp_hit = x.high >= s["tp1"] if s["side"] == "BUY" else x.low <= s["tp1"]
            if sl_hit: res = ("loss", -1.0, x.t); break  # pessimistic if both in one candle
            if tp_hit: res = ("win", s["rr1"], x.t); break
        if res is None and len(seg) >= 48: res = ("expired", 0.0, int(seg.t.iloc[-1]))
        if res: store.close_signal(s["id"], *res)
    if a["side"] != "WAIT" and a.get("plan") and not store.signals("open", 1):
        p = a["plan"]; store.add_signal(a["closed_t"], a["side"], p["entry"], p["stop"], p["tp1"], p["rr1"], a.get("ml_prob_up") or 0)

def record_stats():
    s = store.signals(limit=500); done = [x for x in s if x["status"] in ("win", "loss")]
    w = sum(1 for x in done if x["status"] == "win")
    return {"total": len(s), "closed": len(done), "wins": w, "win_rate": round(w / len(done), 3) if done else None,
            "total_R": round(sum(x["r"] for x in done), 2), "recent": s[:10]}
