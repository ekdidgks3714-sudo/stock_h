"""
Universe Scanner — Phase 4

목표
-----
KOSPI/KOSDAQ 전종목(또는 사용자 지정 유니버스)을 병렬로 스캔하여 다음 3대
필터를 모두 통과하는 종목을 시그널 강도 순으로 랭킹한다.

  1. **VALUE 필터** — 내재가치 대비 N%↑ 저평가 (Graham 공식)
  2. **TREND 필터** — MA 정배열 OR 터틀 20/55일 돌파 OR 도지 패턴 OR 강세 ML 시그널
  3. **VOLUME 필터** — 직전 20일 평균 대비 N%↑ 거래량 급증

설계 원칙
----------
- **Survivorship bias 차단**: pykrx에서 "현재 상장 종목" 만 가져오면 과거 상장폐지
  종목이 누락되어 백테스트가 왜곡됨. 따라서 **현재 시점 스크리닝**용으로만 사용하고,
  결과에 `as_of_date` 를 명시한다. 백테스트는 `quant.backtest`로 별도 진행.
- **API 부하 분산**: ThreadPoolExecutor로 SCANNER_MAX_WORKERS(기본 4) 병렬 호출.
  pykrx는 KRX 서버에 직접 요청하므로 과도한 동시성은 차단당함.
- **실패 격리**: 한 종목 페치/분석 실패가 전체 스캔을 중단시키지 않도록 try-except
  블록으로 격리.
- **점진적 필터링**: 가벼운 가격/거래량 필터 → 무거운 analyzer 호출 순서로 정렬.

주요 API
---------
- `get_kospi_universe()` / `get_kosdaq_universe()` : 현재 상장 티커 리스트
- `scan_universe(...)`                            : 단일 호출로 전체 스캔 + 랭킹
- `quick_screen(...)`                             : 가벼운 가격/거래량 필터만
- `scan_with_filters(...)`                        : 사용자 정의 필터 조합

성능
-----
- pykrx 100 종목 ≈ 90초 (4 워커 기준)
- KOSPI 전종목(950) ≈ 15분
- 캐싱: 동일 날짜 동일 유니버스 재호출 시 in-memory dict 캐시
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Callable, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    SCANNER_MIN_SCORE,
    SCANNER_MAX_WORKERS,
)
from quant.data_loader import fetch_ohlcv, _is_korean_ticker
from quant.analyzer    import analyze, AnalysisResult

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class ScanRow:
    """스캔 결과 1행. ScanResult.to_dataframe()에서 컬럼이 됨."""
    ticker: str
    name: str = ""
    market: str = ""           # 'KOSPI' | 'KOSDAQ' | 'US'
    last_price: float = 0.0
    volume: float = 0.0
    vol_ratio_20d: float = 0.0     # 직전 20일 평균 대비 거래량 비율
    pct_change_1d: float = 0.0
    pct_change_20d: float = 0.0
    overall_score: float = 0.0
    signal: str = ""
    ma_phase: int = 0
    ma_phase_name: str = ""
    macd_state: str = ""
    ichimoku_state: str = ""
    turtle_20d: bool = False
    turtle_55d: bool = False
    intrinsic_discount_pct: float = 0.0  # +면 저평가, -면 고평가
    has_bullish_pattern: bool = False
    error: str = ""


@dataclass
class ScanResult:
    """스캔 통합 결과."""
    rows: List[ScanRow]                  # 모든 결과 (필터 통과 + 실패 종목)
    passed: List[ScanRow] = field(default_factory=list)  # 필터 통과만
    failed: List[ScanRow] = field(default_factory=list)  # 에러 발생
    universe_size: int = 0
    n_scanned: int = 0
    n_passed: int = 0
    n_failed: int = 0
    elapsed_sec: float = 0.0
    as_of: pd.Timestamp = None
    filter_summary: Dict[str, int] = field(default_factory=dict)

    def to_dataframe(self, only_passed: bool = True) -> pd.DataFrame:
        """랭킹 표 형태로 변환."""
        rows = self.passed if only_passed else self.rows
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([asdict(r) for r in rows])
        df = df.sort_values("overall_score", ascending=False).reset_index(drop=True)
        return df

    def top(self, n: int = 20) -> pd.DataFrame:
        return self.to_dataframe(only_passed=True).head(n)


# ════════════════════════════════════════════════════════════════════════════
# 유니버스 로더
# ════════════════════════════════════════════════════════════════════════════
_UNIVERSE_CACHE: Dict[str, Tuple[pd.Timestamp, List[Tuple[str, str]]]] = {}


def _today_yyyymmdd() -> str:
    return datetime.today().strftime("%Y%m%d")


def get_krx_universe(market: str = "KOSPI", date: Optional[str] = None) -> List[Tuple[str, str]]:
    """
    KRX(KOSPI/KOSDAQ) 현재 상장 티커 + 종목명 리스트.

    Returns:
        [(ticker_with_suffix, name), ...] — 예: ('005930.KS', '삼성전자')

    캐싱: market 키로 5분간 메모리 캐시.
    FinanceDataReader 기반 (로그인 불필요).
    """
    market = market.upper()
    if market not in ("KOSPI", "KOSDAQ"):
        raise ValueError(f"Unsupported market: {market}")

    cache_key = market
    cached = _UNIVERSE_CACHE.get(cache_key)
    if cached and (datetime.now() - cached[0]).total_seconds() < 300:
        return cached[1]

    try:
        import FinanceDataReader as fdr
    except ImportError:
        raise ImportError("FinanceDataReader is required. pip install finance-datareader")

    suffix = ".KS" if market == "KOSPI" else ".KQ"
    try:
        df = fdr.StockListing(market)
        result: List[Tuple[str, str]] = []
        for _, row in df.iterrows():
            code = str(row.get("Code", row.get("Symbol", ""))).zfill(6)
            name = str(row.get("Name", ""))
            if code:
                result.append((f"{code}{suffix}", name))
    except Exception as exc:
        logger.error("Failed to fetch %s universe: %s", market, exc)
        return []

    _UNIVERSE_CACHE[cache_key] = (datetime.now(), result)
    logger.info("Loaded %d tickers from %s", len(result), market)
    return result


def get_kospi_universe(date: Optional[str] = None) -> List[Tuple[str, str]]:
    return get_krx_universe("KOSPI", date)


def get_kosdaq_universe(date: Optional[str] = None) -> List[Tuple[str, str]]:
    return get_krx_universe("KOSDAQ", date)


# ════════════════════════════════════════════════════════════════════════════
# 단일 종목 스캔
# ════════════════════════════════════════════════════════════════════════════
def _ma_phase_name(phase: int) -> str:
    return {
        1: "역배열_바닥",
        2: "정배열_초기",
        3: "정배열_안정",
        4: "정배열_과열",
        5: "정배열_와해",
        6: "역배열_반등초기",
    }.get(phase, "UNKNOWN")


def _compute_volume_ratio(df: pd.DataFrame, window: int = 20) -> float:
    """직전 window일 평균 거래량 대비 최근일 거래량 비율."""
    if len(df) < window + 1:
        return 0.0
    recent = float(df["Volume"].iloc[-1])
    past_avg = float(df["Volume"].iloc[-(window + 1):-1].mean())
    if past_avg <= 0:
        return 0.0
    return recent / past_avg


def _detect_doji(df: pd.DataFrame, lookback: int = 3, body_ratio_max: float = 0.15) -> bool:
    """최근 lookback 봉 안에 도지(Body가 전체 캔들의 15% 이하)가 있는지."""
    sub = df.iloc[-lookback:]
    rng = (sub["High"] - sub["Low"]).replace(0, np.nan)
    body = (sub["Close"] - sub["Open"]).abs()
    return bool((body / rng < body_ratio_max).any())


def scan_ticker(
    ticker: str,
    name: str = "",
    start: Optional[str] = None,
    end: Optional[str] = None,
    total_assets: float = 100_000_000,
) -> ScanRow:
    """
    단일 티커를 페치 + 분석하여 ScanRow 반환. 실패 시 error 필드에 메시지.
    """
    market = "KOSPI" if ticker.endswith(".KS") else \
             "KOSDAQ" if ticker.endswith(".KQ") else "US"
    row = ScanRow(ticker=ticker, name=name, market=market)

    try:
        df = fetch_ohlcv(ticker, start=start, end=end)
        if df is None or df.empty or len(df) < 60:
            row.error = "insufficient_data"
            return row

        row.last_price    = float(df["Close"].iloc[-1])
        row.volume        = float(df["Volume"].iloc[-1])
        row.vol_ratio_20d = _compute_volume_ratio(df, 20)
        row.pct_change_1d  = float(df["Close"].pct_change().iloc[-1] * 100)
        row.pct_change_20d = float((df["Close"].iloc[-1] / df["Close"].iloc[-21] - 1) * 100) \
                             if len(df) > 21 else 0.0

        result: AnalysisResult = analyze(ticker, df, total_assets=total_assets)
        row.overall_score   = float(result.overall_score)
        row.signal          = str(result.signal)
        row.ma_phase        = int(result.ma_phase)
        row.ma_phase_name   = _ma_phase_name(result.ma_phase)
        row.macd_state      = str(result.triple_macd.get("consensus", ""))
        row.ichimoku_state  = str(result.ichimoku.get("state", ""))
        row.turtle_20d      = bool(result.turtle_signals.get("entry_20", False))
        row.turtle_55d      = bool(result.turtle_signals.get("entry_55", False))
        if result.intrinsic_discount_pct is not None:
            row.intrinsic_discount_pct = float(result.intrinsic_discount_pct)

        # 강세 패턴 보유 여부
        bullish_patterns = {"DoubleBottom", "InverseHeadAndShoulders", "Flag", "BullishFlag"}
        if isinstance(result.patterns, list):
            row.has_bullish_pattern = any(
                getattr(p, "name", "") in bullish_patterns and
                getattr(p, "confirmed", False)
                for p in result.patterns
            )

        return row
    except Exception as exc:
        row.error = f"{type(exc).__name__}: {exc}"
        logger.debug("scan_ticker failed for %s: %s", ticker, exc)
        return row


# ════════════════════════════════════════════════════════════════════════════
# 필터 함수 (조합 가능)
# ════════════════════════════════════════════════════════════════════════════
def filter_min_score(min_score: float = SCANNER_MIN_SCORE) -> Callable[[ScanRow], bool]:
    return lambda r: r.overall_score >= min_score


def filter_value(min_discount_pct: float = 20.0) -> Callable[[ScanRow], bool]:
    """내재가치 대비 N%↑ 저평가."""
    return lambda r: r.intrinsic_discount_pct >= min_discount_pct


def filter_trend(modes: tuple = ("ma_phase", "turtle", "doji_or_pattern")) -> Callable[[ScanRow], bool]:
    """
    추세 필터 (OR 조합):
      - 'ma_phase': MA 정배열 (phase 2/3/4)
      - 'turtle':   20일 또는 55일 돌파
      - 'macd':     TRIPLE_BULL or DUAL_BULL
      - 'ichimoku': FULL_BULL
      - 'doji_or_pattern': 강세 패턴 확정 (도지 의미는 약하므로 패턴으로 통합)
    """
    def _check(r: ScanRow) -> bool:
        ok = False
        if "ma_phase" in modes and r.ma_phase in (2, 3, 4):
            ok = True
        if "turtle" in modes and (r.turtle_20d or r.turtle_55d):
            ok = True
        if "macd" in modes and r.macd_state in ("TRIPLE_BULL", "DUAL_BULL"):
            ok = True
        if "ichimoku" in modes and r.ichimoku_state == "FULL_BULL":
            ok = True
        if "doji_or_pattern" in modes and r.has_bullish_pattern:
            ok = True
        return ok
    return _check


def filter_volume(min_ratio: float = 2.0) -> Callable[[ScanRow], bool]:
    """직전 20일 평균 대비 N배↑ 거래량."""
    return lambda r: r.vol_ratio_20d >= min_ratio


def filter_signal(allowed: tuple = ("BUY", "STRONG_BUY")) -> Callable[[ScanRow], bool]:
    return lambda r: r.signal in allowed


def filter_price_range(min_price: float = 0, max_price: float = float("inf")) -> Callable[[ScanRow], bool]:
    return lambda r: min_price <= r.last_price <= max_price


def filter_no_error() -> Callable[[ScanRow], bool]:
    return lambda r: not r.error


# ════════════════════════════════════════════════════════════════════════════
# 코어 스캔 엔진 (병렬)
# ════════════════════════════════════════════════════════════════════════════
def _run_parallel_scan(
    universe: List[Tuple[str, str]],
    start: Optional[str],
    end: Optional[str],
    total_assets: float,
    max_workers: int,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[ScanRow]:
    """ThreadPoolExecutor로 병렬 스캔. 진행 상황은 callback으로 통보."""
    rows: List[ScanRow] = []
    n_total = len(universe)
    n_done  = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_meta = {
            ex.submit(scan_ticker, ticker, name, start, end, total_assets): (ticker, name)
            for ticker, name in universe
        }
        for fut in as_completed(future_to_meta):
            ticker, name = future_to_meta[fut]
            try:
                row = fut.result()
            except Exception as exc:
                row = ScanRow(ticker=ticker, name=name, error=f"future_error: {exc}")
            rows.append(row)
            n_done += 1
            if progress_callback is not None:
                try:
                    progress_callback(n_done, n_total, ticker)
                except Exception:
                    pass

    return rows


def scan_universe(
    universe: Optional[List[Tuple[str, str]]] = None,
    market: str = "KOSPI",
    start: Optional[str] = None,
    end: Optional[str] = None,
    total_assets: float = 100_000_000,
    filters: Optional[List[Callable[[ScanRow], bool]]] = None,
    min_score: float = SCANNER_MIN_SCORE,
    max_workers: int = SCANNER_MAX_WORKERS,
    limit: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ScanResult:
    """
    유니버스 전체 스캔 + 필터링 + 랭킹.

    Args:
        universe: [(ticker, name), ...]. None이면 market 인자로 KOSPI/KOSDAQ 자동 로드.
        market:   'KOSPI' | 'KOSDAQ' | 'BOTH' (universe=None 시 사용)
        filters:  ScanRow → bool 함수 리스트. None이면 [min_score, no_error] 기본값.
        min_score: 기본 필터의 최소 overall_score.
        max_workers: 병렬 워커 수.
        limit:    유니버스 크기 제한 (디버깅/테스트용)
        progress_callback(done, total, ticker): UI 진행바 갱신용.

    Returns:
        ScanResult — 통과/실패 분리된 결과.
    """
    t0 = time.time()

    # 1) 유니버스 결정
    if universe is None:
        if market.upper() == "BOTH":
            universe = get_kospi_universe() + get_kosdaq_universe()
        else:
            universe = get_krx_universe(market)
    universe = list(universe)
    if limit is not None:
        universe = universe[:limit]
    n_total = len(universe)
    if n_total == 0:
        logger.warning("scan_universe: empty universe")
        return ScanResult(rows=[], universe_size=0, n_scanned=0)

    # 2) 기본 필터
    if filters is None:
        filters = [filter_min_score(min_score), filter_no_error()]

    # 3) 병렬 스캔
    rows = _run_parallel_scan(
        universe, start, end, total_assets, max_workers, progress_callback,
    )

    # 4) 필터 통과/실패 분리
    passed: List[ScanRow] = []
    failed: List[ScanRow] = []
    filter_counts = {f"filter_{i}": 0 for i in range(len(filters))}

    for r in rows:
        if r.error:
            failed.append(r)
            continue
        ok = True
        for i, fn in enumerate(filters):
            try:
                if not fn(r):
                    ok = False
                    break
                filter_counts[f"filter_{i}"] += 1
            except Exception as exc:
                logger.debug("filter %d crashed on %s: %s", i, r.ticker, exc)
                ok = False
                break
        if ok:
            passed.append(r)

    elapsed = time.time() - t0

    return ScanResult(
        rows=rows,
        passed=passed,
        failed=failed,
        universe_size=n_total,
        n_scanned=len(rows),
        n_passed=len(passed),
        n_failed=len(failed),
        elapsed_sec=elapsed,
        as_of=pd.Timestamp.now(),
        filter_summary=filter_counts,
    )


# ════════════════════════════════════════════════════════════════════════════
# 프리셋 — 자주 쓰는 필터 조합
# ════════════════════════════════════════════════════════════════════════════
def scan_value_trend_volume(
    universe: Optional[List[Tuple[str, str]]] = None,
    market: str = "KOSPI",
    min_value_discount: float = 10.0,
    min_volume_ratio: float = 1.2,
    min_score: float = SCANNER_MIN_SCORE,
    **kwargs,
) -> ScanResult:
    """
    3대 필터:
      1) Value:  내재가치 대비 ≥ min_value_discount % 저평가
      2) Trend:  MA 정배열 OR 터틀 돌파 OR MACD 강세 OR 강세 패턴
      3) Volume: 20일 평균 대비 ≥ min_volume_ratio 배 거래량
      + Score:  overall_score ≥ min_score
    """
    filters = [
        filter_no_error(),
        filter_min_score(min_score),
        filter_value(min_discount_pct=min_value_discount),
        filter_trend(modes=("ma_phase", "turtle", "macd", "doji_or_pattern")),
        filter_volume(min_ratio=min_volume_ratio),
    ]
    return scan_universe(
        universe=universe,
        market=market,
        filters=filters,
        min_score=min_score,
        **kwargs,
    )


def scan_momentum_breakout(
    universe: Optional[List[Tuple[str, str]]] = None,
    market: str = "KOSPI",
    min_volume_ratio: float = 1.2,
    min_score: float = 45.0,
    **kwargs,
) -> ScanResult:
    """순수 모멘텀 — 거래량 + (터틀 돌파 OR MACD 강세) OR (MA 정배열 + 점수 기준).

    min_volume_ratio: 20일 평균 대비 최소 거래량 배수.
    """
    filters = [
        filter_no_error(),
        filter_min_score(min_score),
        filter_volume(min_ratio=min_volume_ratio),
        # 터틀 돌파 OR MACD 강세 OR MA 정배열(phase 2~4) 중 하나라도 만족
        lambda r: (
            r.turtle_20d or r.turtle_55d
            or r.macd_state in ("TRIPLE_BULL", "DUAL_BULL", "BULL")
            or r.ma_phase in (2, 3, 4)
        ),
    ]
    return scan_universe(universe=universe, market=market, filters=filters, **kwargs)


def scan_deep_value(
    universe: Optional[List[Tuple[str, str]]] = None,
    market: str = "KOSPI",
    min_value_discount: float = 20.0,
    min_score: float = 40.0,
    **kwargs,
) -> ScanResult:
    """딥 밸류 — 저평가 + 바닥/반등 또는 정배열 초기."""
    filters = [
        filter_no_error(),
        filter_min_score(min_score),
        filter_value(min_discount_pct=min_value_discount),
        lambda r: r.ma_phase in (1, 2, 6),  # 바닥, 정배열 초기, 반등 초기
    ]
    return scan_universe(universe=universe, market=market, filters=filters, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# 가벼운 사전 필터 (analyzer 호출 없이 빠르게)
# ════════════════════════════════════════════════════════════════════════════
def quick_screen(
    universe: List[Tuple[str, str]],
    min_volume: float = 0,
    min_price: float = 1000,
    max_price: float = float("inf"),
    min_volume_ratio: float = 1.5,
    max_workers: int = SCANNER_MAX_WORKERS,
) -> List[Tuple[str, str]]:
    """
    OHLCV만 페치하여 가격대/거래량/거래량비율 필터로 1차 컷.
    무거운 analyzer 호출 전에 후보군을 빠르게 줄이는 용도.
    """
    def _check(meta: Tuple[str, str]) -> Optional[Tuple[str, str]]:
        ticker, name = meta
        try:
            df = fetch_ohlcv(ticker)
            if df is None or len(df) < 22:
                return None
            last_px  = float(df["Close"].iloc[-1])
            last_vol = float(df["Volume"].iloc[-1])
            avg_vol  = float(df["Volume"].iloc[-21:-1].mean())
            if last_px < min_price or last_px > max_price:
                return None
            if last_vol < min_volume:
                return None
            if avg_vol > 0 and last_vol / avg_vol < min_volume_ratio:
                return None
            return (ticker, name)
        except Exception:
            return None

    out: List[Tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_check, universe):
            if res is not None:
                out.append(res)
    return out


def scan_with_filters(
    universe: List[Tuple[str, str]],
    filters: List[Callable[[ScanRow], bool]],
    **kwargs,
) -> ScanResult:
    """사용자 정의 필터 리스트를 받는 일반 진입점."""
    return scan_universe(universe=universe, filters=filters, **kwargs)
