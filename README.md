# AI Signal Pro: standalone gold market analyst
Independent analysis web app. **No broker, no Exness, no MetaApi, no API keys.** It reads public live candles, follows the Tokyo / London / New York sessions, and tells you trend, pullbacks, liquidity sweeps, entry, stop, targets and when to exit. It does not place trades.

## Run (VS Code)
    python -m venv venv && venv\Scripts\activate      (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    pytest                                            # 7 tests
    uvicorn backend.main:app --reload                 # open http://localhost:8000
Options live in `.env.example` (set them as environment variables). If no live feed is reachable the app shows a red **SIMULATED DATA** banner. Never trade on that.

## Deploy on Render
Push to GitHub, create a Render **Blueprint** from the repo (uses `render.yaml`). Note the generated `DASHBOARD_PASSWORD`. Attach a Disk at `/data` (paid plan) so candles, the model and the track record survive redeploys; without it the app still works but restarts its learning history.

## How it works
| Part | File | What it does |
|---|---|---|
| Data | `data.py` | Yahoo Finance (gold futures `GC=F`) -> Binance `PAXGUSDT` fallback -> labelled simulation. Futures differ slightly from spot XAUUSD. Candles are saved to SQLite and grow every day. |
| Sessions | `sessions.py` | Tokyo 00-09, London 07-16, New York 12-21 UTC (shift +/-1h with daylight saving). Signals are discounted in thin off-hours and boosted in the London/NY overlap. |
| Structure | `structure.py` | Swing highs/lows, unswept liquidity pools (buy-side above, sell-side below, equal highs/lows rank stronger), liquidity sweeps, pullback depth, trend over 2h / 24h / 2 weeks. |
| ML | `model.py`, `features.py` | Gradient-boosting classifier predicting whether price moves +1.5 ATR before -1.5 ATR within 24 candles. 22 features, no look-ahead (unit-tested). Retrained every 24h on all stored candles. |
| Engine | `engine.py` | Combines rule score and ML into BUY / SELL / WAIT, builds the plan (stop beyond the nearest swing, targets at liquidity pools), and answers "should I hold?" for your open trade. |

## Does it really learn? Honest limits
- It retrains daily on the growing candle history, so it keeps adapting.
- Each retrain is scored **out-of-sample** (walk-forward). The dashboard shows that accuracy next to the plain majority baseline. The ML only gets a vote in proportion to its proven edge; with no edge it is switched off and rules alone decide.
- Every BUY/SELL signal is recorded and graded later against real candles (stop hit first = loss), giving a live track record.
- Markets are close to unpredictable on short horizons. Expect modest edges at best, and no tool can promise accurate predictions or guaranteed wins. Use the stop-loss, risk 1% or less per trade, and test on a demo account for weeks before real money.
- "Predicting" liquidity sweeps means showing the nearest unswept pools as likely targets, not certainty.

## API
`GET /api/analysis` · `POST /api/refresh` · `GET /api/candles` · `GET /api/trade-check?side=BUY&entry=3600` · `POST /api/retrain`. Send `x-api-key: <DASHBOARD_PASSWORD>` if set.
