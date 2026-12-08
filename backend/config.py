import os
from dotenv import load_dotenv
load_dotenv(override=True)
def _f(k, d): return float(os.getenv(k, d))
PROVIDER = os.getenv("PROVIDER", "yahoo")
SYMBOL = os.getenv("SYMBOL", "GC=F")
BINANCE_SYMBOL = os.getenv("BINANCE_SYMBOL", "PAXGUSDT")
INTERVAL = os.getenv("INTERVAL", "15m")
ALLOW_SYNTHETIC = os.getenv("ALLOW_SYNTHETIC", "true").lower() == "true"
DATA_DIR = os.getenv("DATA_DIR", "./data")
RETRAIN_HOURS = _f("RETRAIN_HOURS", 24)
LABEL_ATR = _f("LABEL_ATR", 1.5)
HORIZON = int(os.getenv("HORIZON", 24))
PASSWORD = os.getenv("DASHBOARD_PASSWORD", "")
MINUTES = {"5m": 5, "15m": 15, "1h": 60}
