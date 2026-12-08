import datetime as dt
# Approximate UTC windows (shift +/-1h with daylight saving in London/New York).
SESSIONS = {"Tokyo": (0, 9), "London": (7, 16), "New York": (12, 21)}

def active(hour: float) -> list:
    return [n for n, (a, b) in SESSIONS.items() if a <= hour < b]

def label(now=None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc); h = now.hour + now.minute / 60
    act = active(h)
    if "London" in act and "New York" in act: main = "London / New York overlap (highest liquidity)"
    elif act: main = " + ".join(act)
    else: main = "Off-hours (Sydney / late New York, thin liquidity)"
    nxt = sorted(((a - h) % 24, n) for n, (a, b) in SESSIONS.items() if n not in act)
    return {"active": act, "label": main, "next": nxt[0][1] if nxt else None,
            "next_in_h": round(nxt[0][0], 1) if nxt else None, "utc": now.strftime("%H:%M")}
