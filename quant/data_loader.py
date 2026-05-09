"""
OHLCV Data Loader — Phase 0

Supports:
  - Korean stocks via pykrx (.KS / .KQ tickers)
  - US / global stocks via yfinance

Routing: ticker suffix auto-detects the source.
Retry:   pykrx calls retry up to PYKRX_RETRY_COUNT times with linear backoff,
         then fall back to yfinance on total failure.
"""

import time
import logging
import re
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import (
    PYKRX_RETRY_COUNT,
    PYKRX_RETRY_DELAY,
    OHLCV_CACHE_TTL_SECONDS,
)

logger = logging.getLogger(__name__)

# Column mapping from pykrx Korean labels → standard English
_PYKRX_COL_MAP = {
    "시가": "Open",
    "고가": "High",
    "저가": "Low",
    "종가": "Close",
    "거래량": "Volume",
}

_KR_SUFFIX_RE = re.compile(r"\.(KS|KQ|KN)$", re.IGNORECASE)


def _is_korean_ticker(ticker: str) -> bool:
    """Return True if the ticker is identified as a Korean exchange symbol."""
    return bool(_KR_SUFFIX_RE.search(ticker))


def _extract_krx_code(ticker: str) -> str:
    """Convert '005930.KS' → '005930' (6-digit KRX code)."""
    return _KR_SUFFIX_RE.sub("", ticker).strip()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure OHLCV columns exist with correct English names and types."""
    # Rename Korean columns if present
    df = df.rename(columns=_PYKRX_COL_MAP)

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column after normalization: {col}")

    df = df[required].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close"])
    df = df.sort_index()
    return df


def _fetch_pykrx(code: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch OHLCV from pykrx with retry logic.

    Args:
        code:  6-digit KRX code (e.g. '005930')
        start: 'YYYY-MM-DD'
        end:   'YYYY-MM-DD'

    Returns:
        Normalized DataFrame or raises RuntimeError on complete failure.
    """
    try:
        from pykrx import stock as krx_stock
    except ImportError:
        raise ImportError("pykrx is not installed. Run: pip install pykrx")

    # pykrx expects 'YYYYMMDD' format
    from_date = start.replace("-", "")
    to_date   = end.replace("-", "")

    last_exc: Optional[Exception] = None
    for attempt in range(1, PYKRX_RETRY_COUNT + 1):
        try:
            df = krx_stock.get_market_ohlcv_by_date(from_date, to_date, code)
            if df is None or df.empty:
                raise ValueError(f"pykrx returned empty DataFrame for {code}")
            return _normalize_columns(df)
        except Exception as exc:
            last_exc = exc
            wait = PYKRX_RETRY_DELAY * attempt
            logger.warning(
                "pykrx attempt %d/%d failed for %s: %s — retrying in %.1fs",
                attempt, PYKRX_RETRY_COUNT, code, exc, wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"pykrx exhausted {PYKRX_RETRY_COUNT} retries for {code}: {last_exc}"
    )


def _fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch OHLCV from yfinance and normalize."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(f"yfinance returned empty DataFrame for {ticker}")

    # yfinance may return a MultiIndex when multiple tickers are requested;
    # flatten it defensively.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return _normalize_columns(df)


def fetch_ohlcv(
    ticker: str,
    start: Optional[str] = None,
    end:   Optional[str] = None,
    source: str = "auto",
    retry_count: int = PYKRX_RETRY_COUNT,
    retry_delay: float = PYKRX_RETRY_DELAY,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for any ticker with automatic source routing.

    Args:
        ticker:  Stock symbol. Korean: '005930.KS'. US: 'NVDA'.
        start:   Start date 'YYYY-MM-DD'. Defaults to 2 years ago.
        end:     End date   'YYYY-MM-DD'. Defaults to today.
        source:  'auto' | 'kr' | 'us'. 'auto' detects from ticker suffix.
        retry_count: Override for pykrx retry attempts.
        retry_delay: Override for pykrx retry delay seconds.

    Returns:
        pd.DataFrame with columns [Open, High, Low, Close, Volume],
        DatetimeIndex sorted ascending, no NaN in Close.

    Raises:
        ValueError: If data cannot be fetched from any source.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    if start is None:
        start = (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d")

    use_kr = (source == "kr") or (source == "auto" and _is_korean_ticker(ticker))

    if use_kr:
        code = _extract_krx_code(ticker)
        try:
            return _fetch_pykrx(code, start, end)
        except Exception as pykrx_err:
            # pykrx exhausted — fallback to yfinance with the original ticker
            logger.warning(
                "pykrx failed for %s (%s); falling back to yfinance.", ticker, pykrx_err
            )
            try:
                return _fetch_yfinance(ticker, start, end)
            except Exception as yf_err:
                raise ValueError(
                    f"Both pykrx and yfinance failed for {ticker}. "
                    f"pykrx: {pykrx_err} | yfinance: {yf_err}"
                ) from yf_err
    else:
        return _fetch_yfinance(ticker, start, end)


def fetch_multiple(
    tickers: list,
    start: Optional[str] = None,
    end:   Optional[str] = None,
    source: str = "auto",
) -> dict:
    """
    Fetch OHLCV for a list of tickers.

    Returns:
        dict mapping ticker → DataFrame. Tickers that fail are logged and skipped.
    """
    result = {}
    for ticker in tickers:
        try:
            result[ticker] = fetch_ohlcv(ticker, start=start, end=end, source=source)
        except Exception as exc:
            logger.error("Skipping %s: %s", ticker, exc)
    return result


def fetch_daily_returns(
    tickers: list,
    start: Optional[str] = None,
    end:   Optional[str] = None,
    source: str = "auto",
) -> pd.DataFrame:
    """
    Fetch and align daily close returns for multiple tickers.

    Returns:
        pd.DataFrame of daily pct_change returns, columns = tickers,
        index = DatetimeIndex. Missing values filled forward then dropped.
    """
    price_map = fetch_multiple(tickers, start=start, end=end, source=source)

    close_dict = {t: df["Close"] for t, df in price_map.items()}
    prices = pd.DataFrame(close_dict)
    prices = prices.ffill().dropna()
    returns = prices.pct_change().dropna()
    return returns
