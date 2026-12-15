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
import html
import json
import re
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


# --- Static fallback -------------------------------------------------------
# Crawlers and other AIs often read the page without running JS, so
# index.html carries a quiet static snapshot between FALLBACK markers:
# composite, regime, one-line conclusion, journal record, indicator
# scores. When JS runs it replaces the snapshot with live data.
# NOTE: the daily workflow commits data.json only, so this snapshot is
# refreshed only when index.html is pushed again. It therefore always
# states its 기준 시각 and points readers to the page for live data.
# Mirrors PROBABILITY_JOURNAL in index.html; keep the two in sync.
JOURNAL = [
    {"no": 1, "recorded": "2026-12-13", "up": 45, "flat": 35,
     "down": 20, "verify": "2026-12-20", "result": None},
]
CATEGORY_GROUPS = [
    ("추세", ["추세"]),
    ("심리", ["심리"]),
    ("거시", ["거시"]),
    ("밸류 · 경기 · 폭 · 환율", ["밸류", "경기", "시장 폭", "환율"]),
]
SITE_URL = "https://lever-point.github.io/market-regime-dashboard/"


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def _md(date_str: str) -> str:
    parts = str(date_str).split("-")
    return f"{int(parts[1])}/{int(parts[2])}" if len(parts) == 3 else date_str


def fallback_conclusion(payload: dict) -> str:
    scored = [i for i in payload["indicators"]
              if i["counted"] and i["score"] is not None]
    if not scored:
        return ""
    # Same tie-break priority as the JS conclusion (공포·밸류 first).
    priority = ["fg", "buffett", "sahm", "vix", "spx_ma", "nfci", "dxy",
                "hy", "real", "move", "curve", "vix_term", "rsi", "wti",
                "breadth"]

    def tie(i):
        return (len(priority) - priority.index(i["key"])) * 0.01 \
            if i["key"] in priority else 0

    hi = max(scored, key=lambda i: i["score"] + tie(i))
    lo = min(scored, key=lambda i: i["score"] - tie(i))
    return (f"가장 강한 신호는 {hi['label_kr']}({hi['score']}점), "
            f"가장 약한 신호는 {lo['label_kr']}({lo['score']}점)입니다.")


def render_fallback(payload: dict) -> dict[str, str]:
    """Static snapshot sections keyed by FALLBACK marker name."""
    composite = payload["composite"]
    regime = payload["regime"].replace("🟡 ", "").replace("🟢 ", "") \
        .replace("🟠 ", "").replace("🔴 ", "")
    conclusion = fallback_conclusion(payload)
    hist = payload.get("history") or []
    delta = ""
    if len(hist) >= 2 and composite is not None:
        d = round(composite - hist[-2]["composite"], 1)
        if d:
            delta = f" · 전일 대비 {'+' if d > 0 else ''}{d:.1f}"
    summary = (
        f'<div class="summary-main">'
        f'<div class="regime-row"><div class="regime">'
        f'종합 점수 {_esc(composite)} / 100 · {_esc(regime)}{_esc(delta)}'
        f'</div></div>'
        f'<p class="conclusion">오늘의 한 줄 — {_esc(conclusion)}</p>'
        f'<p class="regime-note">예측이 아닌 국면 확인용입니다.</p>'
        f'<p class="updated">아래 내용은 <b>{_esc(payload["updated_at"])}</b> '
        f'기준 정적 스냅샷입니다. 최신 데이터는 이 페이지에서 확인하세요. '
        f'종합 반영 지표 {payload["counted_total"]}개 중 '
        f'{payload["counted_available"]}개 반영</p></div>'
    )
    j = JOURNAL[-1]
    strip = (f'<span class="jlabel">확률 일지 #{j["no"]}</span>'
             f'<span>이번 주 기록 상승 {j["up"]} · 횡보 {j["flat"]} · '
             f'하락 {j["down"]}</span>'
             f'<span class="jverify">{_md(j["verify"])} 검증</span>')
    by_cat: dict[str, list] = {}
    for i in payload["indicators"]:
        by_cat.setdefault(i["category"], []).append(i)
    board_parts = []
    for label, cats in CATEGORY_GROUPS:
        inds = [i for c in cats for i in by_cat.get(c, [])]
        if not inds:
            continue
        rows = "".join(
            f'<li>{_esc(i["label_kr"])}: {_esc(i["value"])} · '
            f'{i["score"] if i["score"] is not None else "데이터 없음"}'
            f'{"점" if i["score"] is not None else ""}'
            f'{" (보너스, 종합 제외)" if not i["counted"] else ""}</li>'
            for i in inds)
        board_parts.append(
            f'<h2 class="cat">{_esc(label)}</h2>'
            f'<ul class="fallback-list">{rows}</ul>')
    record = "".join(
        f'<div class="record-line"><span class="rno">#{e["no"]}</span>'
        f'<span>상승 {e["up"]} · 횡보 {e["flat"]} · 하락 {e["down"]}</span>'
        f'<span class="rmeta">{_md(e["recorded"])} 기록 · '
        f'{("결과 " + _esc(e["result"])) if e["result"] else _md(e["verify"]) + " 검증 예정"}'
        f'</span></div>'
        for e in reversed(JOURNAL))
    scoring = (
        f'<p>각 지표는 장기 매수 매력도 0~100점으로 변환합니다. '
        f'종합 점수는 보너스 지표(원/달러)를 제외한 '
        f'{payload["counted_total"]}개 지표 점수의 단순 평균입니다. '
        f'구간 판정: 65점 이상 공격 · 55점 이상 적극 · 45점 이상 중립 · '
        f'35점 이상 신중 · 그 아래 방어.</p>')
    og_title = f"지렛대 — 시장 국면 {composite} {regime}"
    og_desc = (f"{conclusion} 확률 일지 #{j['no']} 상승 {j['up']} · "
               f"횡보 {j['flat']} · 하락 {j['down']}, "
               f"{_md(j['verify'])} 검증. ({payload['updated_at']} 기준)")
    og = "\n".join([
        f'<meta property="og:title" content="{_esc(og_title)}">',
        f'<meta property="og:description" content="{_esc(og_desc)}">',
        '<meta property="og:type" content="website">',
        f'<meta property="og:url" content="{SITE_URL}">',
        '<meta name="twitter:card" content="summary">',
        f'<meta name="twitter:title" content="{_esc(og_title)}">',
        f'<meta name="twitter:description" content="{_esc(og_desc)}">',
    ])
    return {"og": og, "summary": summary, "journal-strip": strip,
            "board": "".join(board_parts), "record-list": record,
            "scoring-body": scoring}


def update_index_fallback(payload: dict) -> bool:
    """Rewrite the FALLBACK marker sections of index.html in place.
    Returns False (non-fatal) when index.html or markers are missing."""
    path = HERE / "index.html"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    sections = render_fallback(payload)
    for name, body in sections.items():
        pattern = re.compile(
            r"(<!-- FALLBACK:" + re.escape(name) + r" -->).*?"
            r"(<!-- /FALLBACK:" + re.escape(name) + r" -->)",
            re.DOTALL)
        text, n = pattern.subn(
            lambda m: m.group(1) + body + m.group(2), text, count=1)
        if n == 0:
            return False
    path.write_text(text, encoding="utf-8")
    return True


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
    # Refresh the static fallback snapshot for non-JS readers. The
    # workflow commits data.json only, so this reaches the site only
    # when index.html is pushed; the snapshot states its 기준 시각.
    if update_index_fallback(payload):
        print("index.html fallback snapshot refreshed")
    have = [i.label_kr for i in indicators if i.score is not None]
    print(f"data.json written: composite={payload['composite']} "
          f"regime={payload['regime']} market_as_of={market_as_of}")
    print(f"indicators with data ({len(have)}/{len(indicators)}): "
          + ", ".join(have))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
