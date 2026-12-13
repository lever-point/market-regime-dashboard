#!/usr/bin/env python3
"""Market-regime dashboard for a long-term US-stock investor (stdlib only).

Score definition (important): every indicator is mapped to 0-100
"attractiveness for a long-term buyer".
  100 = extreme fear / cheap / tailwind  -> aggressive buying zone
    0 = euphoria / expensive / headwind -> defensive zone
The composite is the plain average of available counted scores.
This is a regime gauge, not a forecast and not financial advice.

Data sources (all free, no API key):
  - Yahoo Finance chart API (prices): S&P 500, VIX, DXY, WTI, KRW, RSP/SPY
  - FRED fredgraph.csv: HY spread, 10Y-2Y, 10Y real yield, Sahm rule,
    Wilshire 5000 / GDP (Buffett indicator)
  - Fallbacks when FRED is unreachable: BLS API unemployment rate
    (Sahm computed directly), Yahoo ^W5000 + World Bank annual GDP
    (Buffett proxy, labeled as such)
  - CNN Fear & Greed graphdata (needs a Referer header)
Every source failure is non-fatal: FRED series fall back to Yahoo proxies
where a sensible one exists, otherwise the row shows as unavailable.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import struct
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


# --------------------------------------------------------------------------- #
# Data model + score mapping
# --------------------------------------------------------------------------- #

@dataclass
class Indicator:
    key: str
    category: str          # Korean group label
    label_kr: str
    label_en: str          # for the PNG (bitmap font is ASCII only)
    value: str = "—"
    score: float | None = None   # 0-100 attractiveness, None = unavailable
    note: str = ""
    counted: bool = True   # bonus rows (KRW) are shown but not averaged


def piecewise(x: float, points: list[tuple[float, float]]) -> float:
    """Linear interpolation through (value, score) anchors, clamped 0-100."""
    pts = sorted(points)
    if x <= pts[0][0]:
        return max(0.0, min(100.0, pts[0][1]))
    if x >= pts[-1][0]:
        return max(0.0, min(100.0, pts[-1][1]))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
            return max(0.0, min(100.0, y0 + t * (y1 - y0)))
    return 50.0


# Threshold tables: (indicator value, attractiveness score).
# Cheap/fearful/tailwind -> high score. See module docstring.
MAP_SPX_MA = [(-15, 95), (-5, 75), (0, 55), (5, 40), (10, 25), (15, 10)]
MAP_RSI = [(20, 90), (30, 75), (45, 55), (55, 45), (70, 25), (80, 10)]
MAP_VIX = [(12, 20), (16, 35), (20, 50), (25, 65), (30, 80), (40, 95)]
MAP_DXY_MA = [(-5, 80), (-2, 65), (0, 50), (2, 35), (5, 20)]      # % vs 200DMA
MAP_WTI_MA = [(-20, 70), (-10, 60), (0, 50), (10, 40), (25, 25)]  # % vs 200DMA
MAP_HY = [(2.5, 25), (3.5, 40), (4.5, 55), (6, 75), (8, 90), (10, 97)]  # spread %
MAP_HY_PROXY = [(-5, 85), (-2, 65), (0, 50), (2, 35)]  # HYG/LQD % vs 200DMA
MAP_CURVE = [(-1, 20), (-0.5, 30), (0, 45), (0.5, 60), (1, 70), (2, 75)]  # pp
MAP_REAL_YIELD = [(-0.5, 85), (0, 70), (1, 50), (1.5, 40), (2, 28), (2.5, 18)]
MAP_TIP_PROXY = [(-5, 25), (0, 50), (5, 75)]  # TIP % vs 200DMA (up = real yield down)
MAP_BUFFETT = [(80, 85), (120, 65), (160, 45), (200, 28), (240, 15)]  # % of GDP
MAP_SAHM = [(0, 65), (0.2, 55), (0.35, 40), (0.5, 25), (0.8, 12)]
MAP_BREADTH = [(20, 85), (40, 65), (55, 50), (70, 35), (85, 20)]  # % above 200DMA
MAP_BREADTH_PROXY = [(-3, 75), (-1, 60), (0, 50), (1, 40), (3, 28)]  # RSP/SPY % vs 200DMA
MAP_KRW_MA = [(-5, 70), (0, 50), (5, 30)]  # % vs 200DMA; weak won = USD assets pricey


def rsi(closes: list[float], period: int = 14) -> float | None:
    """Wilder's RSI. Needs at least period+1 closes."""
    if len(closes) < period + 1:
        return None
    gains = losses = 0.0
    for i in range(1, period + 1):
        diff = closes[i] - closes[i - 1]
        gains += max(diff, 0.0)
        losses += max(-diff, 0.0)
    avg_gain, avg_loss = gains / period, losses / period
    for i in range(period + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(diff, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-diff, 0.0)) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def pct_vs_ma(closes: list[float], window: int = 200) -> float | None:
    if len(closes) < window:
        return None
    ma = sum(closes[-window:]) / window
    return (closes[-1] / ma - 1.0) * 100.0


def ratio_series(a: list[float], b: list[float]) -> list[float]:
    n = min(len(a), len(b))
    return [a[-n + i] / b[-n + i] for i in range(n) if b[-n + i]]


# --------------------------------------------------------------------------- #
# Fetchers (injectable for tests)
# --------------------------------------------------------------------------- #

def _get(url: str, headers: dict | None = None, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_yahoo(ticker: str) -> list[float]:
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(ticker, safe="") + "?range=2y&interval=1d")
    data = json.loads(_get(url))
    result = data["chart"]["result"][0]
    closes = result["indicators"]["quote"][0]["close"]
    return [float(c) for c in closes if c is not None]


def fetch_fred(series: str) -> list[tuple[str, float]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2023-01-01"
    text = _get(url, timeout=12).decode("utf-8", "replace")
    rows = []
    for line in text.strip().splitlines()[1:]:
        date, _, value = line.partition(",")
        try:
            rows.append((date.strip(), float(value)))
        except ValueError:
            continue  # FRED uses "." for missing observations
    if not rows:
        raise ValueError(f"FRED {series}: no data")
    return rows


def fetch_bls_unrate() -> list[tuple[str, float]]:
    """US unemployment rate (BLS LNS14000000, = FRED UNRATE), no key needed.

    FRED's fredgraph.csv times out from some networks; BLS is the primary
    source of the same series and is reachable from GitHub Actions too.
    """
    body = json.dumps({"seriesid": ["LNS14000000"],
                       "startyear": "2022", "endyear": "2099"}).encode()
    req = urllib.request.Request(
        "https://api.bls.gov/publicAPI/v2/timeseries/data/", data=body,
        headers={"User-Agent": UA, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    rows = []
    for r in data["Results"]["series"][0]["data"]:
        if r["period"].startswith("M") and r["period"] != "M13":
            try:
                rows.append((f"{r['year']}-{r['period'][1:]}",
                             float(r["value"])))
            except (TypeError, ValueError):
                continue  # BLS uses "-" for not-yet-published months
    rows.sort()
    if len(rows) < 15:
        raise ValueError("BLS UNRATE: not enough data")
    return rows


def sahm_from_unrate(rows: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Sahm rule: 3-month avg unemployment minus its low over prior 12 months."""
    vals = [v for _, v in rows]
    out = []
    for i in range(2, len(vals)):
        avg3 = sum(vals[i - 2:i + 1]) / 3
        prior = [sum(vals[j - 2:j + 1]) / 3
                 for j in range(max(2, i - 12), i)]
        if prior:
            out.append((rows[i][0], round(avg3 - min(prior), 3)))
    return out


def fetch_worldbank_gdp() -> float:
    """Latest annual US GDP in USD (World Bank, no key)."""
    data = json.loads(_get(
        "https://api.worldbank.org/v2/country/USA/indicator/"
        "NY.GDP.MKTP.CD?format=json&per_page=5"))
    for row in data[1]:
        if row.get("value"):
            return float(row["value"])
    raise ValueError("World Bank GDP: no data")


def fetch_fear_greed() -> float:
    data = json.loads(_get(
        "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
        headers={"Referer": "https://edition.cnn.com/markets/fear-and-greed",
                 "Origin": "https://edition.cnn.com"}))
    return float(data["fear_and_greed"]["score"])


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #

def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def collect_indicators(yahoo=fetch_yahoo, fred=fetch_fred,
                       fear_greed=fetch_fear_greed,
                       bls_unrate=fetch_bls_unrate,
                       worldbank_gdp=fetch_worldbank_gdp) -> list[Indicator]:
    """Fetch everything concurrently; each row degrades gracefully."""
    jobs = {
        "spx": lambda: yahoo("^GSPC"), "vix": lambda: yahoo("^VIX"),
        "dxy": lambda: yahoo("DX-Y.NYB"), "wti": lambda: yahoo("CL=F"),
        "krw": lambda: yahoo("KRW=X"), "rsp": lambda: yahoo("RSP"),
        "spy": lambda: yahoo("SPY"), "hyg": lambda: yahoo("HYG"),
        "lqd": lambda: yahoo("LQD"), "tip": lambda: yahoo("TIP"),
        "tnx": lambda: yahoo("^TNX"), "fvx": lambda: yahoo("^FVX"),
        "hy": lambda: fred("BAMLH0A0HYM2"), "curve": lambda: fred("T10Y2Y"),
        "real": lambda: fred("DFII10"), "sahm": lambda: fred("SAHMREALTIME"),
        "wilshire": lambda: fred("WILL5000PRFC"), "gdp": lambda: fred("GDP"),
        "unrate": bls_unrate, "w5000": lambda: yahoo("^W5000"),
        "gdp_wb": worldbank_gdp,
        "fg": fear_greed,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {k: pool.submit(_safe, fn) for k, fn in jobs.items()}
        d = {k: f.result() for k, f in futures.items()}

    out: list[Indicator] = []

    def add(key, cat, kr, en, value="—", score=None, note="", counted=True):
        out.append(Indicator(key, cat, kr, en, value, score, note, counted))

    # 추세 ------------------------------------------------------------------ #
    spx = d["spx"] or []
    dist = pct_vs_ma(spx)
    if dist is not None:
        add("spx_ma", "추세", "S&P500 200일선", "SPX VS 200DMA",
            f"{dist:+.1f}%", piecewise(dist, MAP_SPX_MA),
            "200일선 위" if dist > 0 else "200일선 아래")
    else:
        add("spx_ma", "추세", "S&P500 200일선", "SPX VS 200DMA", note="데이터 없음")
    r = rsi(spx)
    if r is not None:
        add("rsi", "추세", "RSI(14)", "RSI 14", f"{r:.0f}", piecewise(r, MAP_RSI),
            "과매수" if r >= 70 else "과매도" if r <= 30 else "중립")
    else:
        add("rsi", "추세", "RSI(14)", "RSI 14", note="데이터 없음")

    # 심리 ------------------------------------------------------------------ #
    vix = (d["vix"] or [None])[-1]
    if vix:
        add("vix", "심리", "VIX", "VIX", f"{vix:.1f}", piecewise(vix, MAP_VIX),
            "공포" if vix >= 25 else "안정" if vix < 16 else "보통")
    else:
        add("vix", "심리", "VIX", "VIX", note="데이터 없음")
    fg = d["fg"]
    if fg is not None:
        label = ("극단적 공포" if fg < 25 else "공포" if fg < 45 else
                 "중립" if fg <= 55 else "탐욕" if fg <= 75 else "극단적 탐욕")
        add("fg", "심리", "공포탐욕지수", "FEAR+GREED", f"{fg:.0f}",
            100.0 - fg, label)
    else:
        add("fg", "심리", "공포탐욕지수", "FEAR+GREED", note="데이터 없음")

    # 거시 ------------------------------------------------------------------ #
    for key, ticker_data, kr, en, mapping in (
            ("dxy", d["dxy"], "달러인덱스", "DOLLAR IDX", MAP_DXY_MA),
            ("wti", d["wti"], "WTI 유가", "WTI OIL", MAP_WTI_MA)):
        closes = ticker_data or []
        dist = pct_vs_ma(closes)
        if dist is not None:
            add(key, "거시", kr, en, f"{closes[-1]:,.1f} ({dist:+.1f}%)",
                piecewise(dist, mapping), "200일선 대비")
        else:
            add(key, "거시", kr, en, note="데이터 없음")

    if d["hy"]:
        spread = d["hy"][-1][1]
        add("hy", "거시", "하이일드 스프레드", "HY SPREAD", f"{spread:.2f}%",
            piecewise(spread, MAP_HY),
            "신용 경계" if spread >= 5 else "신용 안정" if spread < 3.5 else "보통")
    else:  # FRED unreachable -> HYG/LQD credit-risk proxy
        ratio = ratio_series(d["hyg"] or [], d["lqd"] or [])
        dist = pct_vs_ma(ratio)
        if dist is not None:
            add("hy", "거시", "신용위험 대용(HYG/LQD)", "CREDIT HYG/LQD",
                f"{dist:+.1f}%", piecewise(dist, MAP_HY_PROXY), "200일선 대비")
        else:
            add("hy", "거시", "하이일드 스프레드", "HY SPREAD", note="데이터 없음")

    if d["curve"]:
        curve = d["curve"][-1][1]
        add("curve", "거시", "장단기 금리차 10Y-2Y", "10Y-2Y CURVE",
            f"{curve:+.2f}%p", piecewise(curve, MAP_CURVE),
            "역전" if curve < 0 else "정상")
    else:
        tnx, fvx = (d["tnx"] or [None])[-1], (d["fvx"] or [None])[-1]
        if tnx and fvx:
            curve = tnx - fvx
            add("curve", "거시", "금리차 대용 10Y-5Y", "10Y-5Y CURVE",
                f"{curve:+.2f}%p", piecewise(curve, MAP_CURVE), "대용 지표")
        else:
            add("curve", "거시", "장단기 금리차 10Y-2Y", "10Y-2Y CURVE",
                note="데이터 없음")

    if d["real"]:
        real = d["real"][-1][1]
        add("real", "거시", "실질금리 10Y", "REAL YIELD 10Y", f"{real:.2f}%",
            piecewise(real, MAP_REAL_YIELD),
            "성장주 부담" if real >= 1.8 else "완화적" if real < 0.8 else "보통")
    else:
        dist = pct_vs_ma(d["tip"] or [])
        if dist is not None:
            add("real", "거시", "실질금리 대용(TIP 추세)", "REAL YLD TIP",
                f"{dist:+.1f}%", piecewise(dist, MAP_TIP_PROXY), "200일선 대비")
        else:
            add("real", "거시", "실질금리 10Y", "REAL YIELD 10Y", note="데이터 없음")

    # 밸류에이션 ------------------------------------------------------------ #
    buffett = None
    buffett_label = "버핏 지수"
    if d["wilshire"] and d["gdp"]:
        # WILL5000PRFC is full market cap in $millions; GDP is $billions SAAR.
        buffett = d["wilshire"][-1][1] / 1000.0 / d["gdp"][-1][1] * 100.0
    elif d["w5000"] and d["gdp_wb"]:
        # Proxy: Wilshire 5000 index level ≈ total market cap in $billions;
        # GDP is latest annual (World Bank), so this lags intra-year growth.
        buffett = d["w5000"][-1] * 1e9 / d["gdp_wb"] * 100.0
        buffett_label = "버핏 지수 대용(W5000/GDP)"
    if buffett is not None:
        add("buffett", "밸류", buffett_label, "BUFFETT IDX", f"{buffett:.0f}%",
            piecewise(buffett, MAP_BUFFETT),
            "고평가" if buffett >= 160 else "저평가" if buffett < 100 else "보통")
    else:
        add("buffett", "밸류", "버핏 지수", "BUFFETT IDX", note="데이터 없음")

    # 경기 ------------------------------------------------------------------ #
    sahm = None
    if d["sahm"]:
        sahm = d["sahm"][-1][1]
    elif d["unrate"]:
        series = sahm_from_unrate(d["unrate"])
        if series:
            sahm = series[-1][1]
    if sahm is not None:
        add("sahm", "경기", "샘 룰(침체 신호)", "SAHM RULE", f"{sahm:.2f}",
            piecewise(sahm, MAP_SAHM),
            "침체 신호" if sahm >= 0.5 else "경계" if sahm >= 0.35 else "안정")
    else:
        add("sahm", "경기", "샘 룰(침체 신호)", "SAHM RULE", note="데이터 없음")

    # 시장 폭 --------------------------------------------------------------- #
    ratio = ratio_series(d["rsp"] or [], d["spy"] or [])
    dist = pct_vs_ma(ratio)
    if dist is not None:
        add("breadth", "시장 폭", "시장 폭 대용(RSP/SPY)", "BREADTH RSP/SPY",
            f"{dist:+.1f}%", piecewise(dist, MAP_BREADTH_PROXY),
            "확산(건강)" if dist > 0 else "소수 주도")
    else:
        add("breadth", "시장 폭", "시장 폭", "BREADTH", note="데이터 없음")

    # 보너스: 원/달러 (종합 점수 제외 — 달러와 중복) ------------------------- #
    krw = d["krw"] or []
    dist = pct_vs_ma(krw)
    if dist is not None:
        add("krw", "환율", "원/달러", "USD/KRW", f"{krw[-1]:,.0f} ({dist:+.1f}%)",
            piecewise(dist, MAP_KRW_MA), "종합 제외", counted=False)
    else:
        add("krw", "환율", "원/달러", "USD/KRW", note="데이터 없음", counted=False)

    return out


def composite_score(indicators: list[Indicator]) -> float | None:
    scores = [i.score for i in indicators if i.counted and i.score is not None]
    return sum(scores) / len(scores) if scores else None


def regime_label(score: float | None) -> str:
    if score is None:
        return "판단 불가"
    if score >= 65:
        return "🟢 공격 구간"
    if score >= 55:
        return "🟢 적극 구간"
    if score >= 45:
        return "🟡 중립 구간"
    if score >= 35:
        return "🟠 신중 구간"
    return "🔴 방어 구간"


def _light(score: float | None) -> str:
    if score is None:
        return "⚪"
    return "🟢" if score >= 65 else "🟡" if score >= 40 else "🔴"


def format_telegram(indicators: list[Indicator],
                    now: datetime | None = None) -> str:
    now_kst = (now or datetime.now(KST)).astimezone(KST)
    score = composite_score(indicators)
    lines = [f"🎮 시장 국면 대시보드 · {now_kst:%m-%d}", ""]
    if score is not None:
        filled = round(score / 10)
        lines.append(f"종합 점수 {score:.0f}/100 · {regime_label(score)}")
        lines.append("█" * filled + "░" * (10 - filled))
        lines.append("(높을수록 장기 매수에 우호적)")
    else:
        lines.append("종합 점수: 데이터 부족")
    current = None
    for ind in indicators:
        if ind.category != current:
            current = ind.category
            lines += ["", f"[{current}]"]
        score_txt = f"{ind.score:.0f}점" if ind.score is not None else "—"
        note = f" · {ind.note}" if ind.note else ""
        lines.append(f"{_light(ind.score)} {ind.label_kr} {ind.value} · {score_txt}{note}")
    lines += ["", "⚠️ 정보 정리용 · 투자 권유 아님 · 지표는 후행성"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Dashboard PNG (manual encoding + 5x7 bitmap font, ASCII labels)
# --------------------------------------------------------------------------- #

_FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11100 10010 10001 10001 10001 10010 11100",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 01010 00100 00100 00100 01010 10001",
    "Y": "10001 01010 00100 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "%": "11001 11010 00010 00100 01000 01011 10011",
    "+": "00000 00100 00100 01110 00100 00100 00000",
    "-": "00000 00000 00000 01110 00000 00000 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
}
_FONT = {k: v.split() for k, v in _FONT.items()}


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def _score_color(score: float) -> tuple[int, int, int]:
    """Red (defensive) -> yellow -> green (aggressive)."""
    if score < 50:
        t = score / 50
        return (239, int(68 + t * (204 - 68)), 68)
    t = (score - 50) / 50
    return (int(239 - t * (239 - 34)), int(204 - t * (204 - 197)), int(68 + t * 26))


def make_dashboard_png(indicators: list[Indicator],
                       composite: float | None) -> bytes:
    width = 900
    row_h = 52
    gauge_h = 400
    height = gauge_h + row_h * len(indicators) + 70
    bg, panel, track, white, gray = ((13, 18, 32), (24, 32, 52), (45, 55, 78),
                                     (243, 244, 246), (156, 163, 175))
    pixels = bytearray(bytes(bg) * width * height)

    def rect(x0, y0, x1, y1, color):
        for y in range(max(0, int(y0)), min(height, int(y1))):
            row = y * width * 3
            for x in range(max(0, int(x0)), min(width, int(x1))):
                pixels[row + x * 3:row + x * 3 + 3] = bytes(color)

    def text(s, x, y, scale=3, color=white):
        for ch in s.upper():
            glyph = _FONT.get(ch, _FONT[" "])
            for gy, bits in enumerate(glyph):
                for gx, bit in enumerate(bits):
                    if bit == "1":
                        rect(x + gx * scale, y + gy * scale,
                             x + (gx + 1) * scale, y + (gy + 1) * scale, color)
            x += 6 * scale
        return x

    def text_width(s, scale=3):
        return len(s) * 6 * scale

    # --- semicircular gauge (CNN Fear & Greed style) ---
    cx, cy, r_out, r_in = width // 2, 340, 270, 185
    for y in range(cy - r_out, cy + 2):
        for x in range(cx - r_out, cx + r_out + 1):
            dx, dy = x - cx, y - cy
            r = math.hypot(dx, dy)
            if r_in <= r <= r_out and dy <= 0:
                frac = math.atan2(-dy, dx) / math.pi  # 1 at left, 0 at right
                score_at = (1.0 - frac) * 100
                color = _score_color(score_at)
                if composite is not None and score_at > composite:
                    color = track  # unfilled part of the arc
                pixels[(y * width + x) * 3:(y * width + x) * 3 + 3] = bytes(color)
    if composite is not None:
        angle = math.pi * (1.0 - composite / 100.0)
        for t in range(0, r_in - 95):
            x, y = cx + t * math.cos(angle), cy - t * math.sin(angle)
            rect(x - 4, y - 4, x + 4, y + 4, white)
        rect(cx - 14, cy - 14, cx + 14, cy + 14, white)
        label = f"{composite:.0f}"
        lx = cx - text_width(label, 12) // 2
        rect(lx - 12, cy - 137, lx + text_width(label, 12) + 12, cy - 28, bg)
        text(label, lx, cy - 125, scale=12)
        sub = "REGIME SCORE"
        text(sub, cx - text_width(sub, 3) // 2, cy - 40, scale=3, color=gray)
    text("0", cx - r_out - 30, cy - 10, scale=3, color=gray)
    text("100", cx + r_out + 8, cy - 10, scale=3, color=gray)

    # --- per-indicator bars ---
    y = gauge_h + 10
    for ind in indicators:
        rect(30, y, width - 30, y + row_h - 10, panel)
        text(ind.label_en[:22], 48, y + 12, scale=3)
        bar_x, bar_w = 430, 300
        rect(bar_x, y + 10, bar_x + bar_w, y + 30, track)
        if ind.score is not None:
            rect(bar_x, y + 10, bar_x + bar_w * ind.score / 100, y + 30,
                 _score_color(ind.score))
            text(f"{ind.score:.0f}", bar_x + bar_w + 16, y + 12, scale=3)
        else:
            text("N/A", bar_x + bar_w + 16, y + 12, scale=3, color=gray)
        y += row_h
    foot = "HIGH SCORE = BUY-FRIENDLY / LOW = DEFENSIVE"
    text(foot, (width - text_width(foot, 2)) // 2, y + 8, scale=2, color=gray)

    raw = b"".join(b"\x00" + bytes(pixels[i * width * 3:(i + 1) * width * 3])
                   for i in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(raw, 9))
            + _png_chunk(b"IEND", b""))


def build_dashboard() -> tuple[list[Indicator], float | None, str, bytes]:
    indicators = collect_indicators()
    score = composite_score(indicators)
    return indicators, score, format_telegram(indicators), \
        make_dashboard_png(indicators, score)


if __name__ == "__main__":
    from pathlib import Path
    inds, comp, txt, png = build_dashboard()
    out = Path("output")
    out.mkdir(exist_ok=True)
    (out / "dashboard-sample.png").write_bytes(png)
    print(txt)
    print(f"\n[composite={comp} png={len(png)} bytes -> output/dashboard-sample.png]")
