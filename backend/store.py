import os, sqlite3
import pandas as pd
from . import config as cfg

def _c():
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    c = sqlite3.connect(os.path.join(cfg.DATA_DIR, "app.db")); c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE IF NOT EXISTS candles(src TEXT,iv TEXT,t INT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(src,iv,t))")
    c.execute("""CREATE TABLE IF NOT EXISTS signals(id INTEGER PRIMARY KEY,t INT,side TEXT,entry REAL,sl REAL,tp1 REAL,rr1 REAL,
                 prob REAL,status TEXT DEFAULT 'open',r REAL,closed_t INT)""")
    return c

def upsert(df, src):
    with _c() as c:
        c.executemany("INSERT OR REPLACE INTO candles VALUES(?,?,?,?,?,?,?,?)",
                      [(src, cfg.INTERVAL, int(r.t), r.open, r.high, r.low, r.close, r.volume) for r in df.itertuples()])

def load(src, limit=20000):
    with _c() as c:
        rows = c.execute("SELECT t,open,high,low,close,volume FROM candles WHERE src=? AND iv=? ORDER BY t DESC LIMIT ?", (src, cfg.INTERVAL, limit)).fetchall()
    return pd.DataFrame([dict(r) for r in rows][::-1])

def add_signal(t, side, entry, sl, tp1, rr1, prob):
    with _c() as c: c.execute("INSERT INTO signals(t,side,entry,sl,tp1,rr1,prob) VALUES(?,?,?,?,?,?,?)", (t, side, entry, sl, tp1, rr1, prob))

def signals(status=None, limit=30):
    with _c() as c:
        q = "SELECT * FROM signals" + (" WHERE status=?" if status else "") + " ORDER BY t DESC LIMIT ?"
        return [dict(r) for r in c.execute(q, (status, limit) if status else (limit,)).fetchall()]

def close_signal(i, status, r, t):
    with _c() as c: c.execute("UPDATE signals SET status=?,r=?,closed_t=? WHERE id=?", (status, r, t, i))
