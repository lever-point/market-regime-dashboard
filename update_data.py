#!/usr/bin/env python3
"""Regenerate data.json for the market-regime dashboard (stdlib only).

Run:  python3 update_data.py
Uses the vendored indicators.py for values/scores, and fetches history
series for sparklines. Sparkline series are in the same unit as the
scored quantity on each card (e.g. % distance from the 200DMA, not the
raw index level), and carry their real date range. Every source
failure is non-fatal.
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


def downsample_dated(rows: list[tuple[str, float]],
                     points: int = 60) -> list[tuple[str, float]]:
    rows = [(d, float(v)) for d, v in rows if v is not None]
    if len(rows) <= points:
        return rows
    step = len(rows) / points
    picked = [rows[int(i * step)] for i in range(points)]
    if picked[-1] != rows[-1]:
        picked[-1] = rows[-1]  # sparkline must end at the card value
    return picked


def rolling_pct_vs_ma(rows: list[tuple[str, float]],
                      window: int = 200) -> list[tuple[str, float]]:
    """% distance from the trailing moving average, dated."""
    vals = [v for _, v in rows]
    out = []
    for end in range(window, len(vals) + 1):
        ma = sum(vals[end - window:end]) / window
        out.append((rows[end - 1][0], (vals[end - 1] / ma - 1.0) * 100.0))
    return out


def rolling_rsi(rows: list[tuple[str, float]],
                days: int = 252) -> list[tuple[str, float]]:
    closes = [v for _, v in rows]
    out = []
    for end in range(max(15, len(closes) - days), len(closes) + 1):
        r = ind.rsi(closes[:end])
        if r is not None:
            out.append((rows[end - 1][0], r))
    return out


def fear_greed_history() -> list[tuple[str, float]]:
    data = json.loads(ind._get(
        "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
        headers={"Referer": "https://edition.cnn.com/markets/fear-and-greed",
                 "Origin": "https://edition.cnn.com"}))
    hist = data.get("fear_and_greed_historical", {}).get("data", [])
    rows = []
    for p in hist:
        if p.get("y") is None:
            continue
        date = ""
        stamp = p.get("x")
        if stamp:
            try:
                date = datetime.fromtimestamp(
                    float(stamp) / 1000, ZoneInfo("America/New_York")
                ).strftime("%Y-%m-%d")
            except (TypeError, ValueError, OSError):
                date = ""
        rows.append((date, float(p["y"])))
    return rows


def collect_history() -> dict[str, dict]:
    """Per-indicator sparkline series in the scored unit, with dates."""
    jobs = {
        "spx": lambda: ind.fetch_yahoo_dated("^GSPC"),
        "vix": lambda: ind.fetch_yahoo_dated("^VIX"),
        "dxy": lambda: ind.fetch_yahoo_dated("DX-Y.NYB"),
        "wti": lambda: ind.fetch_yahoo_dated("CL=F"),
        "krw": lambda: ind.fetch_yahoo_dated("KRW=X"),
        "rsp": lambda: ind.fetch_yahoo_dated("RSP"),
        "spy": lambda: ind.fetch_yahoo_dated("SPY"),
        "hyg": lambda: ind.fetch_yahoo_dated("HYG"),
        "lqd": lambda: ind.fetch_yahoo_dated("LQD"),
        "tip": lambda: ind.fetch_yahoo_dated("TIP"),
        "tnx": lambda: ind.fetch_yahoo_dated("^TNX"),
        "fvx": lambda: ind.fetch_yahoo_dated("^FVX"),
        "hy": lambda: ind.fetch_fred("BAMLH0A0HYM2"),
        "curve": lambda: ind.fetch_fred("T10Y2Y"),
        "real": lambda: ind.fetch_fred("DFII10"),
        "sahm": lambda: ind.fetch_fred("SAHMREALTIME"),
        "sahm_bls": lambda: ind.sahm_from_unrate(ind.fetch_bls_unrate()),
        "wilshire": lambda: ind.fetch_fred("WILL5000PRFC"),
        "gdp": lambda: ind.fetch_fred("GDP"),
        "w5000": lambda: ind.fetch_yahoo_dated("^W5000"),
        "gdp_wb": ind.fetch_worldbank_gdp_dated,
        "fg": fear_greed_history,
        "vix3m": lambda: ind.fetch_yahoo_dated("^VIX3M"),
        "move": lambda: ind.fetch_yahoo_dated("^MOVE"),
        "nfci": lambda: ind.fetch_fred("NFCI"),
        "nfci_chicago": ind.fetch_nfci_chicago,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {k: pool.submit(ind._safe, fn) for k, fn in jobs.items()}
        d = {k: f.result() for k, f in futures.items()}

    def ratio(a, b):
        x, y = d[a] or [], d[b] or []
        n = min(len(x), len(y))
        return [(x[-n + i][0], x[-n + i][1] / y[-n + i][1])
                for i in range(n) if y[-n + i][1]]

    def diff(a, b):
        x, y = d[a] or [], d[b] or []
        n = min(len(x), len(y))
        return [(x[-n + i][0], x[-n + i][1] - y[-n + i][1])
                for i in range(n)]

    def buffett_series():
        if d["wilshire"] and d["gdp"]:
            # Latest quarterly GDP held constant across the window; the
            # card discloses that GDP is a quarterly figure.
            gdp = d["gdp"][-1][1]
            return [(date, v / 1000.0 / gdp * 100.0)
                    for date, v in d["wilshire"]]
        if d["w5000"] and d["gdp_wb"]:
            gdp = d["gdp_wb"][1]
            return [(date, v * 1e9 / gdp * 100.0) for date, v in d["w5000"]]
        return []

    def nfci_series():
        # Same freshness rule as the card: never chart a stale file as
        # if it were the current series.
        if d["nfci"] and ind._fresh_enough(d["nfci"][-1][0], 28):
            return d["nfci"]
        if d["nfci_chicago"] and ind._fresh_enough(d["nfci_chicago"][-1][0], 21):
            return d["nfci_chicago"]
        return []

    def vix_term_series():
        vix_by_date = {dt: v for dt, v in (d["vix"] or []) if dt}
        return [(dt, v - vix_by_date[dt])
                for dt, v in (d["vix3m"] or []) if dt in vix_by_date]

    spx = d["spx"] or []
    raw = {
        # Scored quantity per card: % distance from 200DMA where the
        # score uses it, otherwise the indicator's own level.
        "spx_ma": rolling_pct_vs_ma(spx),
        "rsi": rolling_rsi(spx),
        "vix": d["vix"] or [],
        "fg": d["fg"] or [],
        "dxy": rolling_pct_vs_ma(d["dxy"] or []),
        "wti": rolling_pct_vs_ma(d["wti"] or []),
        "hy": d["hy"] or rolling_pct_vs_ma(ratio("hyg", "lqd")),
        "curve": d["curve"] or diff("tnx", "fvx"),
        "real": d["real"] or rolling_pct_vs_ma(d["tip"] or []),
        "buffett": buffett_series(),
        "sahm": d["sahm"] or d["sahm_bls"] or [],
        "breadth": rolling_pct_vs_ma(ratio("rsp", "spy")),
        "krw": rolling_pct_vs_ma(d["krw"] or []),
        "vix_term": vix_term_series(),
        "move": d["move"] or [],
        "nfci": nfci_series(),
    }
    out = {}
    for key, rows in raw.items():
        # Daily series: last ~1 trading year. Sahm is monthly and NFCI
        # weekly, so keep a longer span and let the period label say so.
        if key == "sahm":
            window = rows
        elif key == "nfci":
            window = rows[-104:]  # ~2 years of weekly readings
        else:
            window = rows[-252:]
        sampled = downsample_dated(window)
        period = ""
        if sampled and sampled[0][0] and sampled[-1][0]:
            period = f"{sampled[0][0]} ~ {sampled[-1][0]}"
            if key == "sahm":
                period += " · 월간"
            if key == "nfci":
                period += " · 주간"
        out[key] = {
            "values": [round(v, 4) for _, v in sampled],
            "period": period,
        }
    return out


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


def carry_forward_nfci(indicators: list) -> None:
    """If today's NFCI fetch failed, keep the previous published value
    for up to 28 days (it is a weekly series with a release lag),
    clearly labeled. Older than that, it stays unavailable."""
    nfci = next((i for i in indicators if i.key == "nfci"), None)
    if nfci is None or nfci.score is not None:
        return
    try:
        prev = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    except Exception:
        return
    old = next((i for i in prev.get("indicators", [])
                if i.get("key") == "nfci" and i.get("score") is not None),
               None)
    if not old or not ind._fresh_enough(old.get("as_of", ""), 28):
        return
    nfci.value = old["value"]
    nfci.score = float(old["score"])
    nfci.note = old.get("note", "")
    nfci.source = old.get("source", "")
    nfci.as_of = old.get("as_of", "")
    nfci.unit = old.get("unit", "")
    nfci.basis = old.get("basis", "")
    nfci.anchors = old.get("anchors")
    nfci.proxy = ("오늘 수집에 실패해 직전 발표 값을 유지합니다. "
                  "주간 지표라 기준일이 며칠 전입니다.")


def main() -> int:
    indicators = ind.collect_indicators()
    carry_forward_nfci(indicators)
    history = collect_history()
    composite = ind.composite_score(indicators)
    now = datetime.now(KST)
    counted = [i for i in indicators if i.counted]
    counted_have = [i for i in counted if i.score is not None]
    # US market close date: the S&P 500 observation date, falling back
    # to the newest dated counted indicator.
    market_as_of = next((i.as_of for i in indicators
                         if i.key == "spx_ma" and i.as_of), "")
    if not market_as_of:
        market_as_of = max((i.as_of for i in counted_have if i.as_of),
                           default="")
    payload = {
        "updated_at": now.strftime("%Y-%m-%d %H:%M KST"),
        "generated_at": now.isoformat(timespec="seconds"),
        "market_as_of": market_as_of,
        "counted_total": len(counted),
        "counted_available": len(counted_have),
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
                "source": i.source,
                "as_of": i.as_of,
                "why": i.why,
                "unit": i.unit,
                "basis": i.basis,
                "anchors": i.anchors,
                "proxy": i.proxy,
                "history": history.get(i.key, {}).get("values", []),
                "history_period": history.get(i.key, {}).get("period", ""),
            }
            for i in indicators
        ],
    }
    out = HERE / "data.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    have = [i.label_kr for i in indicators if i.score is not None]
    print(f"data.json written: composite={payload['composite']} "
          f"regime={payload['regime']} market_as_of={market_as_of}")
    print(f"indicators with data ({len(have)}/{len(indicators)}): "
          + ", ".join(have))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
