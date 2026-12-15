#!/usr/bin/env python3
"""Regenerate data.json for the market-regime dashboard (stdlib only).

Run:  python3 update_data.py
Uses the vendored indicators.py for values/scores, and fetches history
series for sparklines. Every source failure is non-fatal.
"""
from __future__ import annotations

import concurrent.futures
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import indicators as ind

KST = ZoneInfo("Asia/Seoul")
HERE = Path(__file__).resolve().parent


def downsample(series: list[float], points: int = 60) -> list[float]:
    series = [float(x) for x in series if x is not None]
    if len(series) <= points:
        return [round(x, 4) for x in series]
    step = len(series) / points
    return [round(series[int(i * step)], 4) for i in range(points)]


def rolling_rsi(closes: list[float], days: int = 180) -> list[float]:
    out = []
    for end in range(max(15, len(closes) - days), len(closes) + 1):
        r = ind.rsi(closes[:end])
        if r is not None:
            out.append(r)
    return out


def fear_greed_history() -> list[float]:
    data = json.loads(ind._get(
        "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
        headers={"Referer": "https://edition.cnn.com/markets/fear-and-greed",
                 "Origin": "https://edition.cnn.com"}))
    hist = data.get("fear_and_greed_historical", {}).get("data", [])
    return [float(p["y"]) for p in hist if p.get("y") is not None]


def collect_history() -> dict[str, list[float]]:
    jobs = {
        "spx": lambda: ind.fetch_yahoo("^GSPC"),
        "vix": lambda: ind.fetch_yahoo("^VIX"),
        "dxy": lambda: ind.fetch_yahoo("DX-Y.NYB"),
        "wti": lambda: ind.fetch_yahoo("CL=F"),
        "krw": lambda: ind.fetch_yahoo("KRW=X"),
        "rsp": lambda: ind.fetch_yahoo("RSP"),
        "spy": lambda: ind.fetch_yahoo("SPY"),
        "hyg": lambda: ind.fetch_yahoo("HYG"),
        "lqd": lambda: ind.fetch_yahoo("LQD"),
        "tip": lambda: ind.fetch_yahoo("TIP"),
        "tnx": lambda: ind.fetch_yahoo("^TNX"),
        "fvx": lambda: ind.fetch_yahoo("^FVX"),
        "hy": lambda: [v for _, v in ind.fetch_fred("BAMLH0A0HYM2")],
        "curve": lambda: [v for _, v in ind.fetch_fred("T10Y2Y")],
        "real": lambda: [v for _, v in ind.fetch_fred("DFII10")],
        "sahm": lambda: [v for _, v in ind.fetch_fred("SAHMREALTIME")],
        "sahm_bls": lambda: [v for _, v in
                             ind.sahm_from_unrate(ind.fetch_bls_unrate())],
        "wilshire": lambda: [v for _, v in ind.fetch_fred("WILL5000PRFC")],
        "w5000": lambda: ind.fetch_yahoo("^W5000"),
        "fg": fear_greed_history,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {k: pool.submit(ind._safe, fn) for k, fn in jobs.items()}
        d = {k: f.result() for k, f in futures.items()}

    def ratio(a, b):
        return ind.ratio_series(d[a] or [], d[b] or [])

    def diff(a, b):
        x, y = d[a] or [], d[b] or []
        n = min(len(x), len(y))
        return [x[-n + i] - y[-n + i] for i in range(n)]

    spx = d["spx"] or []
    return {
        "spx_ma": downsample(spx[-252:]),
        "rsi": downsample(rolling_rsi(spx)),
        "vix": downsample((d["vix"] or [])[-252:]),
        "fg": downsample((d["fg"] or [])[-252:]),
        "dxy": downsample((d["dxy"] or [])[-252:]),
        "wti": downsample((d["wti"] or [])[-252:]),
        "hy": downsample((d["hy"] or ratio("hyg", "lqd"))[-252:]),
        "curve": downsample((d["curve"] or diff("tnx", "fvx"))[-252:]),
        "real": downsample((d["real"] or d["tip"] or [])[-252:]),
        "buffett": downsample((d["wilshire"] or d["w5000"] or [])[-252:]),
        "sahm": downsample((d["sahm"] or d["sahm_bls"] or [])[-252:]),
        "breadth": downsample(ratio("rsp", "spy")[-252:]),
        "krw": downsample((d["krw"] or [])[-252:]),
    }


def load_score_history() -> list[dict]:
    """Read the accumulated daily composite history from the existing
    data.json. The workflow commits data.json only, so the history lives
    inside it and survives each daily overwrite."""
    try:
        prev = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    except Exception:
        return []
    hist = prev.get("history") or []
    return [h for h in hist
            if isinstance(h, dict) and h.get("date")
            and isinstance(h.get("composite"), (int, float))]


def append_score_history(hist: list[dict], date: str,
                         composite: float | None, regime: str) -> list[dict]:
    if composite is None:
        return hist
    entry = {"date": date, "composite": round(composite, 1), "regime": regime}
    hist = [h for h in hist if h["date"] != date] + [entry]
    hist.sort(key=lambda h: h["date"])
    return hist[-400:]


def main() -> int:
    indicators = ind.collect_indicators()
    history = collect_history()
    composite = ind.composite_score(indicators)
    now = datetime.now(KST)
    payload = {
        "updated_at": now.strftime("%Y-%m-%d %H:%M KST"),
        "composite": round(composite, 1) if composite is not None else None,
        "regime": ind.regime_label(composite),
        "history": append_score_history(
            load_score_history(), now.strftime("%Y-%m-%d"),
            composite, ind.regime_label(composite)),
        "indicators": [
            {
                "key": i.key,
                "category": i.category,
                "label_kr": i.label_kr,
                "label_en": i.label_en,
                "value": i.value,
                "score": round(i.score) if i.score is not None else None,
                "note": i.note,
                "counted": i.counted,
                "history": history.get(i.key, []),
            }
            for i in indicators
        ],
    }
    out = HERE / "data.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    have = [i.label_kr for i in indicators if i.score is not None]
    print(f"data.json written: composite={payload['composite']} "
          f"regime={payload['regime']}")
    print(f"indicators with data ({len(have)}/{len(indicators)}): "
          + ", ".join(have))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
