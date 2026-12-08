import asyncio, os, time
from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from . import config as cfg, data, store, engine, flow
from .features import indicators
from .model import Model

S = {"df": None, "an": None, "src": "", "err": None, "t": 0, "flow": None}
F = {"data": None, "t": 0}  # flow cache (refreshed at most every 15 min)
mdl = Model(); lock = asyncio.Lock()

async def refresh():
    async with lock:
        df, src = await asyncio.to_thread(data.fetch)
        await asyncio.to_thread(store.upsert, df, src); full = await asyncio.to_thread(store.load, src)
        now = time.time()
        if F["data"] is None or now - F["t"] > 900:
            F["data"] = await asyncio.to_thread(flow.fetch_flow)
            F["t"] = now
        S.update(df=full, src=src, t=now, err=None, flow=F["data"])
        S["an"] = await asyncio.to_thread(engine.analyze, full, mdl, cfg.INTERVAL, src, F["data"])
        await asyncio.to_thread(engine.track, full, S["an"])

async def learn():
    if S["df"] is not None and mdl.stale():
        await asyncio.to_thread(mdl.train, S["df"])
        S["an"] = await asyncio.to_thread(engine.analyze, S["df"], mdl, cfg.INTERVAL, S["src"], S.get("flow"))

async def loop():
    while True:
        try: await refresh(); await learn()
        except Exception as e: S["err"] = str(e)
        await asyncio.sleep(60)

@asynccontextmanager
async def life(app):
    t = asyncio.create_task(loop()); yield; t.cancel()

app = FastAPI(title="AI Signal Pro", lifespan=life)
def auth(x_api_key: str = Header(default="")):
    if cfg.PASSWORD and x_api_key != cfg.PASSWORD: raise HTTPException(401, "Bad password")
async def ready():
    if S["an"] is None:
        try: await refresh()
        except Exception as e: raise HTTPException(503, f"Data feed unavailable: {e}")

@app.get("/api/analysis", dependencies=[Depends(auth)])
async def analysis(): await ready(); return {**S["an"], "feed_age_s": round(time.time() - S["t"]), "err": S["err"], "track": engine.record_stats()}

@app.post("/api/refresh", dependencies=[Depends(auth)])
async def force(): await refresh(); return {**S["an"], "feed_age_s": 0, "track": engine.record_stats()}

@app.post("/api/retrain", dependencies=[Depends(auth)])
async def retrain(): await ready(); return await asyncio.to_thread(mdl.train, S["df"])

@app.get("/api/candles", dependencies=[Depends(auth)])
async def candles(n: int = 400):
    await ready(); d = indicators(S["df"]).tail(n)
    return {"candles": [{"time": int(r.t), "open": r.open, "high": r.high, "low": r.low, "close": r.close} for r in d.itertuples()],
            "ema20": [{"time": int(r.t), "value": r.ema20} for r in d.itertuples()], "ema50": [{"time": int(r.t), "value": r.ema50} for r in d.itertuples()]}

@app.get("/api/trade-check", dependencies=[Depends(auth)])
async def check(side: str, entry: float):
    await ready()
    if side not in ("BUY", "SELL"): raise HTTPException(400, "side must be BUY or SELL")
    return await asyncio.to_thread(engine.trade_check, S["df"], mdl, cfg.INTERVAL, S["src"], side, entry)

app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend"), html=True), name="ui")
