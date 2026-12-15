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
                         composite: float | None, regime: str,
                         scores: dict | None = None,
                         counted_available: int | None = None,
                         counted_total: int | None = None) -> list[dict]:
    """Append today's composite plus the per-indicator scores behind it.

    scores holds counted indicators only (None when missing), so a past
    composite can be reconstructed even after the indicator set changes.
    Older entries without scores are kept as-is.
    """
    if composite is None:
        return hist
    entry = {"date": date, "composite": round(composite, 1), "regime": regime}
    if scores is not None:
        entry["scores"] = scores
    if counted_available is not None:
        entry["counted_available"] = counted_available
    if counted_total is not None:
        entry["counted_total"] = counted_total
    hist = [h for h in hist if h["date"] != date] + [entry]
    hist.sort(key=lambda h: h["date"])
    return hist[-400:]


# 결측 폴백 허용 기간(일): 지표 주기보다 넉넉하되, 오래된 값을 현재값처럼
# 보여주지 않는 선. 허용 기간 안이면 직전 유효값을 '직전 값 반영'으로
# 대체하고, 넘으면 제외한 뒤 "N/15개 반영"으로 표시한다.
CARRY_MAX_AGE_DAYS = {
    "nfci": 28,     # 주간 + 발표 지연
    "sahm": 75,     # 월간 + 발표 지연
    "buffett": 45,  # GDP 분기/연간
}
CARRY_DEFAULT_MAX_AGE_DAYS = 10  # 일간 지표


def carry_forward_missing(indicators: list) -> None:
    """오늘 수집에 실패한 지표는 직전 발표 값을 허용 기간 안에서만
    대체 반영한다(status='carried'). 허용 기간을 넘기면 결측으로 두고
    종합 평균에서 제외한다. 기준일(as_of)은 원래 날짜를 유지하므로
    반복 대체돼도 나이가 계속 쌓여 결국 제외된다."""
    missing = [i for i in indicators if i.score is None]
    if not missing:
        return
    try:
        prev = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    except Exception:
        return
    prev_by_key = {i.get("key"): i for i in prev.get("indicators", [])}
    for cur in missing:
        old = prev_by_key.get(cur.key)
        if not old or old.get("score") is None:
            continue
        max_age = CARRY_MAX_AGE_DAYS.get(cur.key, CARRY_DEFAULT_MAX_AGE_DAYS)
        if not ind._fresh_enough(old.get("as_of", ""), max_age):
            continue
        cur.value = old["value"]
        cur.score = float(old["score"])
        cur.note = old.get("note", "")
        cur.source = old.get("source", "")
        cur.as_of = old.get("as_of", "")
        cur.unit = old.get("unit", "")
        cur.basis = old.get("basis", "")
        cur.anchors = old.get("anchors")
        cur.fx_change_pct = old.get("fx_change_pct")
        cur.fx_dist_pct = old.get("fx_dist_pct")
        cur.fx_reading = old.get("fx_reading", "")
        cur.status = "carried"
        cur.proxy = (f"오늘 수집에 실패해 직전 값({cur.as_of} 기준)을 "
                     "반영합니다.")


# --- Static fallback -------------------------------------------------------
# Crawlers and other AIs often read the page without running JS, so
# index.html carries a quiet static snapshot between FALLBACK markers:
# composite, regime, one-line conclusion, journal record, indicator
# scores. When JS runs it replaces the snapshot with live data.
# NOTE: the daily workflow commits data.json only, so this snapshot is
# refreshed only when index.html is pushed again. It therefore always
# states its 기준 시각 and points readers to the page for live data.
# Mirrors PROBABILITY_JOURNAL in index.html; keep the two in sync.
# 판정 기준(index/base_*/threshold)은 기록 시점에 함께 저장하며 이후
# 수정하지 않는다. 결과는 적중/불일치 모두 누적 공개한다.
JOURNAL = [
    {"no": 1, "recorded": "2026-12-13", "recorded_score": 52.7,
     "up": 45, "flat": 35,
     "down": 20, "verify": "2026-12-20", "result": None,
     "result_close": None,
     "index": "S&P 500", "base_date": "2026-12-11",
     "base_close": 7066.17, "threshold_pct": 1.0,
     "up_line": 7136.83, "down_line": 6995.51},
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


# 최고·최저 신호 동점 시 서사가 강한 지표 우선 (JS와 동일 규칙)
SIGNAL_PRIORITY = ["fg", "buffett", "sahm", "vix", "spx_ma", "nfci", "dxy",
                   "hy", "real", "move", "curve", "vix_term", "rsi", "wti",
                   "breadth"]


def signal_extremes(payload: dict):
    """(가장 강한 매수 신호, 가장 강한 경계 신호) — 종합 반영 지표만."""
    scored = [i for i in payload["indicators"]
              if i["counted"] and i["score"] is not None]
    if not scored:
        return None, None

    def tie(i):
        return (len(SIGNAL_PRIORITY) - SIGNAL_PRIORITY.index(i["key"])) * 0.01 \
            if i["key"] in SIGNAL_PRIORITY else 0

    hi = max(scored, key=lambda i: i["score"] + tie(i))
    lo = min(scored, key=lambda i: i["score"] - tie(i))
    return hi, lo


def fallback_conclusion(payload: dict) -> str:
    """오늘의 한 줄: 전문용어 없이 50자 이내 (JS conclusion과 동일 규칙)."""
    hi, lo = signal_extremes(payload)
    if hi is None:
        return ""
    if hi["score"] >= 60 and lo["score"] <= 40:
        return "공포 신호와 비싼 가격 신호가 함께 있는 날입니다."
    if lo["score"] >= 55:
        return "대부분의 신호가 싸다고 말하는 날입니다."
    if hi["score"] <= 45:
        return "대부분의 신호가 비싸다고 말하는 날입니다."
    return "신호가 서로 엇갈리는 날입니다."


def fallback_guide(payload: dict) -> str:
    """상충 신호 상태 설명 한 줄. 규칙 기반 템플릿, 권유 표현 금지."""
    hi, lo = signal_extremes(payload)
    if hi is None:
        return ""
    if hi["score"] >= 60 and lo["score"] <= 40:
        return ("단기 공포·조정 신호와 구조적 부담·고평가 신호가 함께 있어, "
                "종합 점수만으로 방향을 정하기 어려운 상태입니다.")
    if lo["score"] >= 55:
        return "매수 신호가 경계 신호보다 우세한 상태입니다."
    if hi["score"] <= 45:
        return "경계 신호가 매수 신호보다 우세한 상태입니다."
    return "매수 신호와 경계 신호가 비슷하게 섞인 상태입니다."


def journal_criteria_text(j: dict) -> str:
    return (f"{j['index']} {_md(j['base_date'])} 종가 "
            f"{j['base_close']:,.2f} 기준, "
            f"+{j['threshold_pct']:.0f}% 초과({j['up_line']:,.2f} 초과) 상승 · "
            f"−{j['threshold_pct']:.0f}% 미만({j['down_line']:,.2f} 미만) 하락 · "
            f"그 사이 횡보")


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
    hi, lo = signal_extremes(payload)
    signals = ""
    if hi is not None:
        signals = (
            f'<div class="signals">'
            f'<div class="signal hi"><span class="slabel">가장 강한 매수 신호</span>'
            f'<span class="sname">{_esc(hi["label_kr"])} {_esc(hi["score"])}점</span></div>'
            f'<div class="signal lo"><span class="slabel">가장 강한 경계 신호</span>'
            f'<span class="sname">{_esc(lo["label_kr"])} {_esc(lo["score"])}점</span></div>'
            f'</div>'
            f'<p class="guide">{_esc(fallback_guide(payload))}</p>')
    summary = (
        f'<div class="summary-main">'
        f'<div class="regime-row"><div class="regime">'
        f'종합 점수 {_esc(composite)} / 100 · {_esc(regime)}{_esc(delta)}'
        f'</div></div>'
        f'<p class="legend">점수가 높을수록 공포·저평가, 낮을수록 탐욕·고평가입니다.</p>'
        f'<p class="conclusion">오늘의 한 줄 — {_esc(conclusion)}</p>'
        f'{signals}'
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
             f'<span class="jverify">{_esc(j["index"])} '
             f'±{j["threshold_pct"]:.0f}% 기준 · {_md(j["verify"])} 검증</span>')
    by_cat: dict[str, list] = {}
    for i in payload["indicators"]:
        by_cat.setdefault(i["category"], []).append(i)
    board_parts = []
    for label, cats in CATEGORY_GROUPS:
        inds = [i for c in cats for i in by_cat.get(c, [])]
        if not inds:
            continue
        def row(i):
            if i["score"] is None:
                return (f'<li>{_esc(i["label_kr"])}: 데이터 없음 '
                        f'(종합 점수에서 제외)</li>')
            extra = ""
            if i.get("status") == "carried":
                extra += " (직전 값 반영)"
            if not i["counted"]:
                extra += " (종합 점수 미반영)"
                if i.get("fx_reading"):
                    extra += f' — {_esc(i["fx_reading"])}'
            return (f'<li>{_esc(i["label_kr"])}: {_esc(i["value"])} · '
                    f'{i["score"]}점{extra}</li>')
        rows = "".join(row(i) for i in inds)
        board_parts.append(
            f'<h2 class="cat">{_esc(label)}</h2>'
            f'<ul class="fallback-list">{rows}</ul>')
    def record_row(e):
        if e["result"]:
            close = (f' ({e["result_close"]:,.2f})'
                     if e.get("result_close") else "")
            outcome = f'결과 {_esc(e["result"])}{close}'
        else:
            outcome = f'{_md(e["verify"])} 검증 예정'
        score = (f' · 당시 점수 {e["recorded_score"]}'
                 if e.get("recorded_score") is not None else "")
        return (f'<tr><td class="rno">#{e["no"]}<br>'
                f'<span class="rmeta">{_md(e["recorded"])} 기록{score}</span></td>'
                f'<td>상승 {e["up"]} · 횡보 {e["flat"]} · 하락 {e["down"]}</td>'
                f'<td class="rcriteria">{_esc(journal_criteria_text(e))}</td>'
                f'<td>{outcome}</td></tr>')
    record = (
        '<table class="record-table"><thead><tr><th>기록</th><th>예측 확률</th>'
        '<th>판정 기준 (기록 시점 고정)</th><th>결과</th></tr></thead><tbody>'
        + "".join(record_row(e) for e in reversed(JOURNAL))
        + '</tbody></table>'
        '<p class="record-note">판정 기준은 기록할 때 함께 저장하고 이후 바꾸지 '
        '않습니다. 결과는 적중·불일치 모두 누적 공개합니다. '
        '당시 점수는 게시물 기준이며, 그날 최종 종합 점수와 다를 수 있습니다.</p>')
    scoring = (
        f'<p>각 지표는 <b>장기 매수 매력도 0~100점</b>으로 변환합니다. '
        f'공포·침체·하락 압력이 클수록 점수가 높고, '
        f'과열·탐욕·고평가일수록 낮습니다.</p>'
        f'<p>종합 점수는 원/달러를 제외한 '
        f'{payload["counted_total"]}개 지표 점수의 단순 평균입니다. '
        f'데이터가 없는 지표는 허용 기간 안이면 직전 값을 반영하고, '
        f'넘으면 평균에서 제외한 뒤 반영 개수를 표시합니다.</p>'
        f'<p>구간 판정: 65점 이상 공격 · 55점 이상 적극 · 45점 이상 중립 · '
        f'35점 이상 신중 · 그 아래 방어.</p>'
        f'<p>공포탐욕지수에는 변동성 등 심리 요소가 이미 들어가 있어 VIX와 '
        f'일부 겹칠 수 있습니다. VIX·VIX 기간구조·MOVE도 변동성을 다른 '
        f'각도로 보는 지표라 중복 반영 가능성이 있습니다.</p>')
    og_title = f"지렛대 — 시장 국면 {composite} {regime}"
    extremes = (f"매수 신호 {hi['label_kr']} {hi['score']}점, "
                f"경계 신호 {lo['label_kr']} {lo['score']}점. "
                if hi is not None else "")
    og_desc = (f"{conclusion} {extremes}확률 일지 #{j['no']} 상승 {j['up']} · "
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
    carry_forward_missing(indicators)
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
            composite, ind.regime_label(composite),
            scores={i.key: (round(i.score) if i.score is not None else None)
                    for i in counted},
            counted_available=len(counted_have),
            counted_total=len(counted)),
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
                "status": i.status,
                "fx_change_pct": i.fx_change_pct,
                "fx_dist_pct": i.fx_dist_pct,
                "fx_reading": i.fx_reading,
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
