"""
Batch Analyze — 여러 티커를 병렬로 fetch + analyze.

기존 quant.scanner.scan_universe 의 ThreadPoolExecutor 패턴을 차용.
실패 종목은 로그만 남기고 결과 dict에서 제외.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

import pandas as pd

from quant.data_loader import fetch_ohlcv
from quant.analyzer import analyze, AnalysisResult
from config.settings import SCANNER_MAX_WORKERS

logger = logging.getLogger(__name__)


def batch_analyze(
    tickers:        List[str],
    total_assets:   float = 10_000_000,
    period_days:    int   = 730,
    max_workers:    int   = SCANNER_MAX_WORKERS,
    swing_order:    int   = 5,
    progress_cb:    Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, AnalysisResult]:
    """
    여러 티커에 대해 fetch_ohlcv + analyze 를 병렬 실행.

    Args:
        tickers:      분석 대상 티커 리스트
        total_assets: 자금관리 계산용 시드머니
        period_days:  과거 며칠치 OHLCV를 가져올지 (기본 2년)
        max_workers:  병렬 워커 수
        swing_order:  스윙 탐지 민감도
        progress_cb:  (done, total, ticker) 형태의 콜백 (Streamlit progress bar 등)

    Returns:
        {ticker: AnalysisResult} — 실패 종목은 dict에서 제외
    """
    if not tickers:
        return {}

    end   = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=period_days)).strftime("%Y-%m-%d")

    out: Dict[str, AnalysisResult] = {}

    def _one(t: str):
        df = fetch_ohlcv(t, start=start, end=end)
        if df is None or len(df) < 30:
            raise ValueError(f"OHLCV 데이터 부족: {len(df) if df is not None else 0}봉")
        return t, analyze(t, df, total_assets=total_assets, swing_order=swing_order)

    total = len(tickers)
    done  = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_one, t): t for t in tickers}
        for fut in as_completed(futures):
            tk = futures[fut]
            try:
                ticker, result = fut.result()
                out[ticker] = result
            except Exception as exc:
                logger.warning("batch_analyze 실패 (%s): %s", tk, exc)
            done += 1
            if progress_cb:
                try:
                    progress_cb(done, total, tk)
                except Exception:
                    pass

    return out


def compute_current_weights(
    holdings_with_current_price: List[tuple],  # [(ticker, shares, current_price), ...]
) -> pd.Series:
    """현재가 기준으로 보유 비중(weight) 계산. 합계 1.0 정규화."""
    values = {}
    total = 0.0
    for ticker, shares, price in holdings_with_current_price:
        v = float(shares) * float(price)
        values[ticker] = v
        total += v
    if total <= 0:
        return pd.Series(dtype=float)
    return pd.Series({k: v / total for k, v in values.items()})
