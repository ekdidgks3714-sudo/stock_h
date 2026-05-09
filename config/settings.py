"""
Central configuration for the Ultimate Quant System.

API keys are resolved in priority order:
  1. Streamlit secrets (.streamlit/secrets.toml)
  2. Environment variables
  3. Empty string fallback (triggers graceful warnings in each module)

Never hardcode secrets in this file.
"""

import os


def _get_secret(key: str, default: str = "") -> str:
    """Resolve a secret from Streamlit secrets or environment variables."""
    try:
        import streamlit as st
        val = st.secrets.get(key, None)
        if val is not None:
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


# ── API Keys ────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = _get_secret("GEMINI_API_KEY")
FRED_API_KEY: str   = _get_secret("FRED_API_KEY")
DART_API_KEY: str   = _get_secret("DART_API_KEY")

# ── Data Fetching ────────────────────────────────────────────────────────────
PYKRX_RETRY_COUNT: int   = 3
PYKRX_RETRY_DELAY: float = 1.5    # seconds; multiplied by attempt number (linear backoff)
YFINANCE_PERIOD_DEFAULT: str = "2y"
OHLCV_CACHE_TTL_SECONDS: int = 3600  # 1 hour

# ── Technical Analysis Defaults ──────────────────────────────────────────────
SWING_ORDER: int           = 5     # argrelextrema order: bars on each side must be lower/higher
ATR_PERIOD: int            = 20
ATR_STOP_MULTIPLIER: float = 2.0   # 2N trailing stop (turtle rule)
RISK_PCT_PER_TRADE: float  = 0.01  # 1% of total assets risked per unit
VOL_PROFILE_BINS: int      = 50
LOOKBACK_FIBONACCI: int    = 120   # bars to scan for the major wave (fib retracement)
TRENDLINE_MIN_R2: float    = 0.70  # minimum R² for a trendline to be considered valid
PATTERN_TOLERANCE: float   = 0.03  # price tolerance for pattern matching (3%)
BREAKOUT_BUFFER: float     = 0.003 # trendline breakout buffer (0.3%)

# ── Machine Learning ─────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT: float       = 0.80
XGBOOST_N_ESTIMATORS: int     = 200
LGBM_N_ESTIMATORS: int        = 200
PREDICTION_HORIZON_DAYS: int  = 5   # predict N-bar forward return sign

# ── Portfolio Optimization ───────────────────────────────────────────────────
RISK_FREE_RATE: float    = 0.035   # 3.5% (approximate Korean CD rate)
TARGET_VOLATILITY: float = 0.15    # 15% annualized volatility target

# 사용자 리스크 프로필 → 최적화 제약 매핑 (포트폴리오 최적화 v2)
#   bounds:           per-asset weight (min, max)
#   target_return:    None이면 MinVariance / MaxSharpe 기반
#   target_volatility: 정보 표시용
#   cov_method:       'sample' | 'ledoit_wolf'
#   primary:          이 프로필이 추천하는 대표 포트폴리오 키
PROFILE_CONFIG: dict = {
    "안정": dict(bounds=(0.02, 0.25), target_return=None,  target_volatility=0.10,
                cov_method="ledoit_wolf", primary="min_variance"),
    "중립": dict(bounds=(0.00, 0.35), target_return=0.12,  target_volatility=0.15,
                cov_method="ledoit_wolf", primary="max_sharpe"),
    "공격": dict(bounds=(0.00, 0.50), target_return=0.25,  target_volatility=0.22,
                cov_method="sample",      primary="target_return"),
}

# ── Backtesting ──────────────────────────────────────────────────────────────
BACKTEST_INITIAL_CASH: float = 100_000_000  # 100M KRW default
BACKTEST_COMMISSION: float   = 0.00015      # 0.015% (Korean discount broker)
BACKTEST_SLIPPAGE: float     = 0.001        # 0.1% per trade

# ── Scanner ──────────────────────────────────────────────────────────────────
SCANNER_MIN_SCORE: float = 60.0  # minimum overall_score (0-100) to include
SCANNER_MAX_WORKERS: int = 4     # ThreadPoolExecutor workers

# ── FRED Macro Series IDs ────────────────────────────────────────────────────
FRED_SERIES: dict = {
    "fed_funds_rate":   "FEDFUNDS",
    "us_10y_yield":     "DGS10",
    "us_2y_yield":      "DGS2",
    "us_cpi_yoy":       "CPIAUCSL",
    "us_m2":            "M2SL",
    "us_unemployment":  "UNRATE",
    "dxy":              "DTWEXBGS",   # USD index (broad)
    "vix":              "VIXCLS",
    "hy_spread":        "BAMLH0A0HYM2",  # High-yield spread (OAS)
    "ism_manufacturing":"NAPM",          # ISM Manufacturing PMI
}

# ── Default Universes ────────────────────────────────────────────────────────
DEFAULT_KR_UNIVERSE: list = [
    "005930.KS",  # 삼성전자
    "000660.KS",  # SK하이닉스
    "373220.KS",  # LG에너지솔루션
    "005380.KS",  # 현대차
    "035420.KS",  # NAVER
    "207940.KS",  # 삼성바이오로직스
    "068270.KS",  # 셀트리온
    "028260.KS",  # 삼성물산
    "012330.KS",  # 현대모비스
    "000270.KS",  # 기아
    "035720.KS",  # 카카오
    "051910.KS",  # LG화학
    "006400.KS",  # 삼성SDI
    "009150.KS",  # 삼성전기
    "032830.KS",  # 삼성생명
]

DEFAULT_US_UNIVERSE: list = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META",
    "TSLA", "ASML", "TSM", "AVGO", "AMD",
    "NFLX", "ALAB", "UUUU",
]

# ── Ichimoku Periods ─────────────────────────────────────────────────────────
ICHIMOKU_TENKAN: int  = 9
ICHIMOKU_KIJUN: int   = 26
ICHIMOKU_SENKOU: int  = 52

# ── Moving Average Periods ────────────────────────────────────────────────────
MA_FAST: int   = 5
MA_MID: int    = 20
MA_SLOW: int   = 40

# Band width thresholds (% gap between MA_FAST and MA_SLOW)
MA_BAND_OVEREXTENDED: float = 15.0  # > 15% → likely pullback
MA_BAND_COIL: float         = 2.0   # < 2%  → breakout imminent
