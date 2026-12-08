import os, datetime as dt
import numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from . import config as cfg
from .features import features, indicators, FEATS

def label(df, atr, k, H):
    """Triple barrier: 1 if price rises k*ATR before falling k*ATR within H candles, 0 if the reverse, NaN if neither/ambiguous."""
    c, h, l, a = df.close.values, df.high.values, df.low.values, atr.values; n = len(c); y = np.full(n, np.nan)
    for i in range(n - 1):
        if np.isnan(a[i]): continue
        up, dn = c[i] + k * a[i], c[i] - k * a[i]
        for j in range(i + 1, min(n, i + H + 1)):
            hu, hd = h[j] >= up, l[j] <= dn
            if hu and hd: break
            if hu: y[i] = 1; break
            if hd: y[i] = 0; break
    return y

def _clf(): return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_depth=3, l2_regularization=1.0, random_state=0)

class Model:
    def __init__(self):
        self.clf, self.meta = None, {}; self.path = os.path.join(cfg.DATA_DIR, "model.joblib"); self.load()
    def load(self):
        if os.path.exists(self.path):
            o = joblib.load(self.path); self.clf, self.meta = o["clf"], o["meta"]
    def stale(self):
        t = self.meta.get("trained_at")
        return self.clf is None or not t or (dt.datetime.utcnow() - dt.datetime.fromisoformat(t)).total_seconds() > cfg.RETRAIN_HOURS * 3600
    def weight(self):
        """How much the ML output is trusted: only the out-of-sample edge over always-guessing-the-majority counts."""
        if not self.meta.get("oos_acc"): return 0.0
        base = max(self.meta["base_rate"], 1 - self.meta["base_rate"])
        return float(np.clip((self.meta["oos_acc"] - base) / 0.08, 0, 1))
    def prob_up(self, f_row):
        if self.clf is None or f_row.isna().any(): return None
        return float(self.clf.predict_proba(f_row[FEATS].values.reshape(1, -1))[0, 1])
    def train(self, df):
        f = features(df); y = label(df, indicators(df).atr, cfg.LABEL_ATR, cfg.HORIZON)
        m = f.notna().all(axis=1).values & ~np.isnan(y); X, yv = f[m].values, y[m]
        if len(yv) < 400: return {"ok": False, "reason": f"only {len(yv)} labelled samples (need 400)"}
        pred = np.full(len(yv), np.nan)
        for tr, te in TimeSeriesSplit(4, gap=cfg.HORIZON).split(X):
            pred[te] = _clf().fit(X[tr], yv[tr]).predict_proba(X[te])[:, 1]
        ev = ~np.isnan(pred); acc = float(((pred[ev] > .5) == yv[ev]).mean())
        conf = ev & ((pred > .58) | (pred < .42))
        hit = float(((pred[conf] > .5) == yv[conf]).mean()) if conf.sum() >= 20 else None
        self.clf = _clf().fit(X, yv)
        self.meta = {"trained_at": dt.datetime.utcnow().isoformat(), "samples": int(len(yv)), "oos_acc": acc, "base_rate": float(yv[ev].mean()),
                     "confident_hit_rate": hit, "confident_n": int(conf.sum()), "weight": 0}
        self.meta["weight"] = self.weight(); os.makedirs(cfg.DATA_DIR, exist_ok=True)
        joblib.dump({"clf": self.clf, "meta": self.meta}, self.path)
        return {"ok": True, **self.meta}
