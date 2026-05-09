"""
시장 데이터 수집 레이어 — yfinance 기반 섹터 ETF 수익률.
Naver/RSS 헤드라인 대신 실제 ETF 가격 데이터를 사용하여 Gemini에 의미 있는
시장 맥락을 제공한다.
"""

import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

# ── 한국 섹터 ETF (KOSPI 상장) ────────────────────────────────────
KR_SECTOR_ETFS: dict[str, str] = {
    "반도체":     "091160.KS",   # KODEX 반도체
    "2차전지":    "305720.KS",   # KODEX 2차전지산업
    "바이오/헬스케어": "244580.KS", # KODEX 바이오
    "방산":       "459010.KS",   # KODEX 방산
    "AI/로봇":    "472460.KS",   # KODEX AI반도체핵심장비
    "조선":       "455860.KS",   # TIGER 조선TOP10
    "금융":       "139270.KS",   # KODEX 금융
    "자동차":     "091180.KS",   # KODEX 자동차
    "소비재":     "228790.KS",   # TIGER 코스피중형주 (proxy)
}

# ── 미국 섹터 ETF ─────────────────────────────────────────────────
US_SECTOR_ETFS: dict[str, str] = {
    "Technology (XLK)":         "XLK",
    "Semiconductors (SOXX)":    "SOXX",
    "AI/Data Centers (AIQ)":    "AIQ",
    "Healthcare (XLV)":         "XLV",
    "Energy (XLE)":             "XLE",
    "Financials (XLF)":         "XLF",
    "Defense (ITA)":            "ITA",
    "Clean Energy (ICLN)":      "ICLN",
    "Consumer Discret. (XLY)":  "XLY",
}

# ── 주요 개별 종목 (한국 + 미국) ─────────────────────────────────
KEY_STOCKS: dict[str, str] = {
    # 한국
    "삼성전자":   "005930.KS",
    "SK하이닉스": "000660.KS",
    "LG에너지솔루션": "373220.KS",
    "현대차":    "005380.KS",
    "NAVER":     "035420.KS",
    # 미국
    "NVIDIA":    "NVDA",
    "Apple":     "AAPL",
    "Microsoft": "MSFT",
    "Tesla":     "TSLA",
    "ASML":      "ASML",
}


# ── 내부 유틸 ─────────────────────────────────────────────────────

def _pct_change(ticker: str, period: str = "1mo") -> float | None:
    """단일 티커의 기간 수익률(%)을 반환. 실패 시 None."""
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if df.empty or len(df) < 2:
            return None
        close = df["Close"].dropna()
        if len(close) < 2:
            return None
        return float((close.iloc[-1] / close.iloc[0] - 1) * 100)
    except Exception:
        return None


def _batch_pct_change(
    ticker_map: dict[str, str],
    period: str = "1mo",
    delay: float = 0.3,
) -> dict[str, float | None]:
    """티커 맵 전체의 수익률을 순차적으로 수집한다. rate-limit 방지 delay 포함."""
    results: dict[str, float | None] = {}
    for name, ticker in ticker_map.items():
        results[name] = _pct_change(ticker, period)
        time.sleep(delay)
    return results


# ── 공개 API ─────────────────────────────────────────────────────

def collect_sector_performance(
    include_kr: bool = True,
    include_us: bool = True,
    include_stocks: bool = True,
) -> tuple[str, int]:
    """
    KR/US 섹터 ETF 및 주요 종목의 1주·1개월 수익률을 수집하여
    Gemini 프롬프트용 구조화 텍스트로 반환한다.

    반환: (market_text, item_count)
    """
    today = date.today().isoformat()
    lines: list[str] = [f"=== 시장 데이터 수집일: {today} ===\n"]
    count = 0

    if include_kr:
        lines.append("## 한국 섹터 ETF 수익률")
        lines.append(f"{'섹터':<20} {'1주(%)':<10} {'1개월(%)'}")
        lines.append("-" * 42)
        perf_1w  = _batch_pct_change(KR_SECTOR_ETFS, "5d")
        perf_1m  = _batch_pct_change(KR_SECTOR_ETFS, "1mo")
        for name in KR_SECTOR_ETFS:
            w  = perf_1w.get(name)
            m  = perf_1m.get(name)
            ws = f"{w:+.1f}%" if w is not None else "N/A"
            ms = f"{m:+.1f}%" if m is not None else "N/A"
            lines.append(f"{name:<20} {ws:<10} {ms}")
            count += 1
        lines.append("")

    if include_us:
        lines.append("## 미국 섹터 ETF 수익률")
        lines.append(f"{'섹터':<28} {'1주(%)':<10} {'1개월(%)'}")
        lines.append("-" * 50)
        perf_1w = _batch_pct_change(US_SECTOR_ETFS, "5d")
        perf_1m = _batch_pct_change(US_SECTOR_ETFS, "1mo")
        for name in US_SECTOR_ETFS:
            w  = perf_1w.get(name)
            m  = perf_1m.get(name)
            ws = f"{w:+.1f}%" if w is not None else "N/A"
            ms = f"{m:+.1f}%" if m is not None else "N/A"
            lines.append(f"{name:<28} {ws:<10} {ms}")
            count += 1
        lines.append("")

    if include_stocks:
        lines.append("## 주요 개별 종목 수익률")
        lines.append(f"{'종목':<20} {'1주(%)':<10} {'1개월(%)'}")
        lines.append("-" * 42)
        perf_1w = _batch_pct_change(KEY_STOCKS, "5d")
        perf_1m = _batch_pct_change(KEY_STOCKS, "1mo")
        for name in KEY_STOCKS:
            w  = perf_1w.get(name)
            m  = perf_1m.get(name)
            ws = f"{w:+.1f}%" if w is not None else "N/A"
            ms = f"{m:+.1f}%" if m is not None else "N/A"
            lines.append(f"{name:<20} {ws:<10} {ms}")
            count += 1

    text = "\n".join(lines)
    return text, count
