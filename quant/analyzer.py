"""
Ultimate Technical Analysis Engine — Phase 1
=============================================
월스트리트 탑티어 퀀트 헤지펀드 수준의 12개 핵심 알고리즘.
UI 로직 완전 분리 — 이 모듈은 수치 계산만 담당하며 Streamlit/Plotly를 import하지 않는다.

구현된 알고리즘:
  1.  detect_swings()          — scipy 극값 기반 스윙 고/저점 탐지
  2.  compute_trendlines()     — 선형 회귀 빗각(저항/지지) 자동 작도 + 돌파 감지
  3.  compute_fibonacci()      — 주요 파동 기반 피보나치 되돌림 & 연장 레벨
  4.  detect_patterns()        — 쌍고점/쌍바닥/헤드앤숄더/삼각수렴/깃발 패턴 인식
  5.  compute_volume_profile() — 가격대별 매물대(Volume Profile) & POC 산출
  6.  compute_ma_grand_cycle() — 5/20/40일 이평선 대순환 6국면 분석
  7.  compute_triple_macd()    — (5-20)(5-40)(20-40) 3중 MACD 합의 + 속임수 필터
  8.  compute_ichimoku()       — 일목균형표 구름 돌파 분석
  9.  compute_stochastic()     — Fast/Slow %K/%D + 다이버전스(역행) 트랩 감지
  10. compute_turtle_signals() — 터틀 트레이딩 20/55일 돌파 신호
  11. compute_position_size()  — ATR 기반 터틀 자금관리 & 트레일링 손절선
  12. compute_intrinsic_value()— (BPS×1 + EPS×1.5) / 2.5 내재가치 및 이격도
  13. analyze()                — 오케스트레이터 + 종합점수(0~100) 산출
"""

import math
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from scipy.signal import argrelextrema

from config.settings import (
    ATR_PERIOD,
    ATR_STOP_MULTIPLIER,
    BREAKOUT_BUFFER,
    ICHIMOKU_KIJUN,
    ICHIMOKU_SENKOU,
    ICHIMOKU_TENKAN,
    LOOKBACK_FIBONACCI,
    MA_BAND_COIL,
    MA_BAND_OVEREXTENDED,
    MA_FAST,
    MA_MID,
    MA_SLOW,
    PATTERN_TOLERANCE,
    RISK_PCT_PER_TRADE,
    SWING_ORDER,
    TRENDLINE_MIN_R2,
    VOL_PROFILE_BINS,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너 (AnalysisResult)
# 모든 하위 함수의 결과를 단일 객체에 집약.
# ML 엔진, 백테스터, UI 레이어가 이 객체만 참조하면 된다.
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnalysisResult:
    ticker: str
    df: pd.DataFrame                   # OHLCV + 모든 보조지표 컬럼 포함

    # ── 스윙 ────────────────────────────────────────────────────────────────
    swing_highs: np.ndarray            # df 내 국소 고점 행 인덱스 배열
    swing_lows:  np.ndarray            # df 내 국소 저점 행 인덱스 배열

    # ── 빗각(추세선) ─────────────────────────────────────────────────────────
    trendlines: Dict                   # {"resistance": {...}, "support": {...}}

    # ── 차트 패턴 ────────────────────────────────────────────────────────────
    patterns: List[Dict]               # [{"type": str, "confirmed": bool, ...}]

    # ── 피보나치 ─────────────────────────────────────────────────────────────
    fib_levels: Dict                   # {"0.236": price, "0.382": price, ...}

    # ── 매물대(Volume Profile) ────────────────────────────────────────────────
    volume_profile: pd.DataFrame       # columns: [price_level, volume, is_poc, in_value_area]
    poc_price: float                   # Point of Control (가장 많이 거래된 가격대)

    # ── 이평선 대순환 ─────────────────────────────────────────────────────────
    ma_phase: int                      # 1~6 국면 번호
    ma_signals: Dict                   # phase_name, slope, band_width 등 상세

    # ── 3중 MACD ──────────────────────────────────────────────────────────────
    triple_macd: Dict                  # macd_5_20/5_40/20_40, consensus, false_signal_risk

    # ── 일목균형표 ────────────────────────────────────────────────────────────
    ichimoku: Dict                     # tenkan, kijun, senkou_a, senkou_b, chikou, breakout

    # ── 스토캐스틱 ───────────────────────────────────────────────────────────
    stochastic: Dict                   # fast/slow %K/%D, divergence, overbought, oversold

    # ── 터틀 신호 ────────────────────────────────────────────────────────────
    turtle_signals: Dict               # entry_20, entry_55, exit_10, s_wave_stage

    # ── 자금관리 ─────────────────────────────────────────────────────────────
    position_size: Dict                # atr_20, unit_shares, trailing_stop, ...

    # ── 기업 내재가치 ─────────────────────────────────────────────────────────
    intrinsic_value: Optional[float]       # Graham 변형 공식 계산값
    intrinsic_discount_pct: Optional[float]  # 양수 = 저평가, 음수 = 고평가

    # ── 종합 점수 & 신호 ──────────────────────────────────────────────────────
    overall_score: float               # 0~100 강세 종합점수
    signal: str                        # STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL

    # ── 향후 전망 (Forecast) ─────────────────────────────────────────────────
    # direction(bullish/bearish/neutral), confidence(0~1),
    # short_term/mid_term: {"bias","low","high","mid","days"},
    # key_levels: {"support","resistance","target","stop_loss"},
    # rationale: 근거 메시지 리스트, ml_proba: ML 5일후 상승확률(없으면 None)
    forecast: Dict = field(default_factory=dict)

    # ── 거래량 신호 (Volume Confirmation / Deception) ────────────────────────
    # classifications, vol_ratio, obv, obv_divergence, climax, dry_up, breakout,
    # latest, recent_summary, deceit_score, warnings
    volume_signals: Dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 스윙 고/저점 탐지 (Swing High/Low Detection)
# ═══════════════════════════════════════════════════════════════════════════════

def detect_swings(
    df: pd.DataFrame,
    order: int = SWING_ORDER,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    scipy.signal.argrelextrema를 이용해 국소 고점(Swing High)과 저점(Swing Low)을 탐지한다.

    알고리즘:
      - argrelextrema(arr, np.greater, order=N): 좌우로 N봉씩 비교해서
        중심봉이 모두보다 High가 높은 경우만 극대값(고점)으로 인정.
      - 마찬가지로 np.less로 Low 극소값(저점)을 탐지.
      - order 값이 클수록 노이즈 필터링이 강해지나 중요한 반전점을 놓칠 수 있음.
        기본값 5는 일봉 기준으로 실전에서 가장 균형 잡힌 파라미터.

    Args:
        df:    OHLCV DataFrame (DatetimeIndex)
        order: 좌우로 비교할 봉 수 (기본 5)

    Returns:
        (swing_high_indices, swing_low_indices) — df 내 행 번호 배열(정수)
    """
    if len(df) < 2 * order + 1:
        # 데이터가 너무 짧아 극값 탐지 불가 → 빈 배열 반환
        return np.array([], dtype=int), np.array([], dtype=int)

    high_arr = df["High"].values
    low_arr  = df["Low"].values

    # argrelextrema: (indices,) 형태의 튜플 반환 → [0]으로 배열 추출
    swing_high_idx = argrelextrema(high_arr, np.greater, order=order)[0]
    swing_low_idx  = argrelextrema(low_arr,  np.less,    order=order)[0]

    # 극값 품질 필터: 인접 비극값 대비 0.5% 이상 차이나는 극값만 유효
    # (0.5% 미만 차이는 수평권 노이즈일 가능성이 높음)
    min_gap_pct = 0.005

    def _filter(indices: np.ndarray, values: np.ndarray, is_high: bool) -> np.ndarray:
        valid = []
        for idx in indices:
            left  = values[max(0, idx - order): idx]
            right = values[idx + 1: min(len(values), idx + order + 1)]
            neighbors = np.concatenate([left, right])
            if len(neighbors) == 0:
                continue
            ref = values[idx]
            avg_neighbor = np.mean(neighbors)
            gap = abs(ref - avg_neighbor) / (avg_neighbor + 1e-9)
            if gap >= min_gap_pct:
                valid.append(idx)
        return np.array(valid, dtype=int)

    swing_high_idx = _filter(swing_high_idx, high_arr, is_high=True)
    swing_low_idx  = _filter(swing_low_idx,  low_arr,  is_high=False)

    return swing_high_idx, swing_low_idx


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 자동 빗각(추세선) 작도 (Trendline Auto-Draw)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_trendlines(
    df: pd.DataFrame,
    swing_high_indices: np.ndarray,
    swing_low_indices:  np.ndarray,
    min_touches: int = 2,
) -> Dict:
    """
    스윙 고점 → 저항 빗각(하락 추세선), 스윙 저점 → 지지 빗각(상승 추세선)을
    최소자승법(np.polyfit, 1차 다항식)으로 자동 계산한다.

    알고리즘:
      1. 스윙 고점들의 (x=봉 번호, y=고가) 좌표로 1차 선형 회귀 수행.
         → slope(기울기), intercept(절편) 추출.
      2. R² = 1 - SS_res/SS_tot 로 추세선 적합도(신뢰도) 계산.
         R² < TRENDLINE_MIN_R2(0.70) 이면 고점들이 너무 산재 → 유효 추세선 없음.
      3. 현재 추세선값(current_value): 마지막 봉의 x 위치에서 직선 y값.
      4. 돌파 감지: 최근 종가 > current_value × (1 + BREAKOUT_BUFFER) → 상향 돌파.
         최근 종가 < current_value × (1 - BREAKOUT_BUFFER) → 하향 돌파.

    NOTE: slope 단위는 "봉당 가격 변화량". 연환산을 원하면 slope * 252 사용.

    Returns:
        {
          "resistance": {
              "slope": float | None,
              "intercept": float,
              "r2": float,
              "current_value": float,
              "breakout": bool,
              "breakout_type": "upward" | "downward" | "none",
              "x_start": int, "y_start": float,
              "x_end":   int, "y_end":   float,
          },
          "support": { ... 동일 구조 ... }
        }
    """
    close_last = float(df["Close"].iloc[-1])
    n_bars     = len(df)
    x_last     = n_bars - 1

    def _fit_line(indices: np.ndarray, values: np.ndarray, label: str) -> Dict:
        """선형 회귀 후 결과 딕셔너리 반환. 데이터 부족 시 None slope 반환."""
        if len(indices) < min_touches:
            return {
                "slope": None, "intercept": np.nan, "r2": 0.0,
                "current_value": np.nan,
                "breakout": False, "breakout_type": "none",
                "x_start": None, "y_start": None,
                "x_end": None,   "y_end": None,
            }

        x = indices.astype(float)
        y = values

        # 1차 선형 회귀 (polyfit deg=1)
        slope, intercept = np.polyfit(x, y, 1)

        # R² 계산: 1 - 잔차제곱합 / 전체분산
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1.0 - (ss_res / (ss_tot + 1e-12))

        if r2 < TRENDLINE_MIN_R2:
            # 고점/저점들이 직선에 잘 맞지 않음 → 추세선 무효
            slope = None

        current_value = (slope * x_last + intercept) if slope is not None else np.nan

        breakout = False
        breakout_type = "none"
        if slope is not None and not np.isnan(current_value):
            upper_band = current_value * (1.0 + BREAKOUT_BUFFER)
            lower_band = current_value * (1.0 - BREAKOUT_BUFFER)
            if close_last > upper_band:
                breakout, breakout_type = True, "upward"
            elif close_last < lower_band:
                breakout, breakout_type = True, "downward"

        x_start = int(indices[0])
        y_start = float(slope * x_start + intercept) if slope is not None else float(values[0])
        x_end   = int(indices[-1])
        y_end   = float(slope * x_end + intercept) if slope is not None else float(values[-1])

        return {
            "slope": slope,
            "intercept": float(intercept),
            "r2": float(r2),
            "current_value": float(current_value) if not np.isnan(current_value) else None,
            "breakout": breakout,
            "breakout_type": breakout_type,
            "x_start": x_start, "y_start": y_start,
            "x_end":   x_end,   "y_end":   y_end,
        }

    # 저항선: 스윙 고점들 위에 그은 선 (고점이 낮아지면 하락 추세, 높아지면 상승 채널 상단)
    resistance = _fit_line(
        swing_high_indices,
        df["High"].values[swing_high_indices],
        "resistance",
    )

    # 지지선: 스윙 저점들 아래에 그은 선
    support = _fit_line(
        swing_low_indices,
        df["Low"].values[swing_low_indices],
        "support",
    )

    return {"resistance": resistance, "support": support}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 피보나치 되돌림 (Fibonacci Retracement)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fibonacci(
    df: pd.DataFrame,
    swing_high_indices: np.ndarray,
    swing_low_indices:  np.ndarray,
    lookback_bars: int = LOOKBACK_FIBONACCI,
) -> Dict:
    """
    최근 주요 파동(고점~저점 또는 저점~고점)을 기준으로 피보나치 되돌림 레벨을 계산한다.

    알고리즘:
      1. lookback_bars 구간 내에서 가장 최근의 스윙 고점과 저점을 찾는다.
      2. 파동 방향 판별:
         - 마지막 스윙 고점 > 마지막 스윙 저점 (시간상 고점이 더 나중)
           → 고점에서 되돌아오는 하락 되돌림 구간.
           → wave_top = 스윙 고가, wave_bottom = 스윙 저가
         - 반대: 저점에서 반등하는 상승 파동
      3. 되돌림 레벨 = wave_top - ratio × (wave_top - wave_bottom)
         (상승 파동 기준: 되돌림은 고점에서 아래로 내려오는 수평선)
      4. 연장(Extension) 레벨 1.272, 1.618: 목표가 산출용.

    Returns:
        {
          "wave_top": float, "wave_bottom": float, "direction": "up" | "down",
          "0.236": float, "0.382": float, "0.5": float,
          "0.618": float, "0.786": float,
          "1.272": float, "1.618": float,
        }
    """
    n = len(df)
    start_idx = max(0, n - lookback_bars)

    # lookback 구간 내 스윙 인덱스만 추출
    highs_in_range = swing_high_indices[swing_high_indices >= start_idx]
    lows_in_range  = swing_low_indices[swing_low_indices  >= start_idx]

    if len(highs_in_range) == 0 or len(lows_in_range) == 0:
        # 스윙이 없는 경우: 단순히 구간 내 절대 고/저가 사용
        sub = df.iloc[start_idx:]
        wave_top    = float(sub["High"].max())
        wave_bottom = float(sub["Low"].min())
        direction   = "up"
    else:
        last_high_idx = int(highs_in_range[-1])
        last_low_idx  = int(lows_in_range[-1])

        wave_top    = float(df["High"].iloc[last_high_idx])
        wave_bottom = float(df["Low"].iloc[last_low_idx])

        # 파동 방향: 마지막으로 발생한 극값이 무엇인지로 현재 방향 결정
        direction = "down" if last_high_idx > last_low_idx else "up"

    span = wave_top - wave_bottom
    if span <= 0:
        span = 1.0  # 방어: 0으로 나누기 방지

    # 되돌림 비율 (황금비율 기반)
    ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    # 연장 비율 (추세 지속 목표가)
    ext_ratios = [1.272, 1.618, 2.0, 2.618]

    levels: Dict = {
        "wave_top":    wave_top,
        "wave_bottom": wave_bottom,
        "direction":   direction,
    }

    for r in ratios:
        # 상승 파동 기준: 0.0 = 고점, 1.0 = 저점
        levels[str(r)] = round(wave_top - r * span, 2)

    for r in ext_ratios:
        # 연장선: 저점을 기준으로 파동 크기의 r배 위
        levels[str(r)] = round(wave_bottom + r * span, 2)

    return levels


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 차트 패턴 인식 (Chart Pattern Recognition)
# ═══════════════════════════════════════════════════════════════════════════════

def detect_patterns(
    df: pd.DataFrame,
    swing_high_indices: np.ndarray,
    swing_low_indices:  np.ndarray,
) -> List[Dict]:
    """
    알고리즘적 차트 패턴 탐지. 최근 스윙을 역순으로 탐색하여 다음 패턴을 감지한다:
      - Double Top (쌍고점)
      - Double Bottom (쌍바닥)
      - Head & Shoulders (헤드앤숄더)
      - Inverse Head & Shoulders (역헤드앤숄더)
      - Ascending Triangle / Descending Triangle / Symmetrical Triangle
      - Flag (깃발형)

    공통 허용 오차: PATTERN_TOLERANCE = 3% (가격 유사성 판단 기준)

    Returns:
        list of dicts, each dict: {
          "type": str,
          "start_idx": int,      # 패턴 시작 봉 인덱스
          "end_idx":   int,      # 패턴 종료 봉 인덱스 (현재 또는 최근 봉)
          "key_prices": dict,    # 패턴 구성 가격들 (H1, H2, valley 등)
          "target_price": float, # 패턴 완성 시 예상 목표가
          "confirmed": bool,     # 종가 기준 패턴 확정 여부
          "confidence": float,   # 0~1 신뢰도
          "direction": "bullish" | "bearish",
        }
    """
    patterns: List[Dict] = []
    close_last = float(df["Close"].iloc[-1])
    highs = df["High"].values
    lows  = df["Low"].values
    closes = df["Close"].values
    tol = PATTERN_TOLERANCE

    # ── Double Top (쌍고점) ─────────────────────────────────────────────────
    # 조건: 최근 스윙 고점 2개가 서로 ±3% 이내 유사한 가격대이고,
    #        두 고점 사이에 5% 이상 하락한 계곡이 존재해야 함.
    if len(swing_high_indices) >= 2:
        h2_idx = int(swing_high_indices[-1])
        h1_idx = int(swing_high_indices[-2])
        H2 = highs[h2_idx]
        H1 = highs[h1_idx]

        # 두 고점이 충분히 근접한가? (±3%)
        if abs(H1 - H2) / (H1 + 1e-9) < tol:
            # 두 고점 사이 구간의 최저가 = 계곡(valley)
            valley_low = lows[h1_idx: h2_idx + 1].min() if h2_idx > h1_idx else np.nan

            if not np.isnan(valley_low):
                h_avg = (H1 + H2) / 2
                # 계곡이 고점 평균 대비 5% 이상 낮아야 유효한 계곡
                if (h_avg - valley_low) / h_avg >= 0.05:
                    target = valley_low - (h_avg - valley_low)  # 대칭 하락 목표
                    # 확정: 현재 종가가 계곡 저가 아래로 마감
                    confirmed = close_last < valley_low
                    similarity = 1.0 - abs(H1 - H2) / (H1 + 1e-9) / tol
                    patterns.append({
                        "type":        "DoubleTop",
                        "start_idx":   h1_idx,
                        "end_idx":     h2_idx,
                        "key_prices":  {"H1": H1, "H2": H2, "valley": valley_low},
                        "target_price": target,
                        "confirmed":   confirmed,
                        "confidence":  round(min(similarity, 1.0), 3),
                        "direction":   "bearish",
                    })

    # ── Double Bottom (쌍바닥) ──────────────────────────────────────────────
    # Double Top의 거울상: 스윙 저점 2개가 유사하고, 사이에 상향 피크가 있어야 함.
    if len(swing_low_indices) >= 2:
        l2_idx = int(swing_low_indices[-1])
        l1_idx = int(swing_low_indices[-2])
        L2 = lows[l2_idx]
        L1 = lows[l1_idx]

        if abs(L1 - L2) / (L1 + 1e-9) < tol:
            peak_high = highs[l1_idx: l2_idx + 1].max() if l2_idx > l1_idx else np.nan

            if not np.isnan(peak_high):
                l_avg = (L1 + L2) / 2
                if (peak_high - l_avg) / l_avg >= 0.05:
                    target    = peak_high + (peak_high - l_avg)
                    confirmed = close_last > peak_high
                    similarity = 1.0 - abs(L1 - L2) / (L1 + 1e-9) / tol
                    patterns.append({
                        "type":        "DoubleBottom",
                        "start_idx":   l1_idx,
                        "end_idx":     l2_idx,
                        "key_prices":  {"L1": L1, "L2": L2, "peak": peak_high},
                        "target_price": target,
                        "confirmed":   confirmed,
                        "confidence":  round(min(similarity, 1.0), 3),
                        "direction":   "bullish",
                    })

    # ── Head & Shoulders (헤드앤숄더) ──────────────────────────────────────
    # 조건: 고점 3개 중 가운데(Head)가 가장 높고,
    #        양 어깨(Left/Right Shoulder)가 서로 ±5% 이내.
    #        넥라인(Neckline) = 두 계곡의 평균 저가.
    if len(swing_high_indices) >= 3 and len(swing_low_indices) >= 2:
        h_idx = [int(swing_high_indices[i]) for i in [-3, -2, -1]]
        LS, HD, RS = highs[h_idx[0]], highs[h_idx[1]], highs[h_idx[2]]

        # 헤드가 양 어깨보다 높아야 함
        if HD > LS and HD > RS:
            # 양 어깨 유사도 체크 (±5%)
            if abs(LS - RS) / (LS + 1e-9) < 0.05:
                # 두 계곡 저가: Head 좌우
                lows_left  = lows[h_idx[0]: h_idx[1] + 1].min()
                lows_right = lows[h_idx[1]: h_idx[2] + 1].min()
                neckline   = (lows_left + lows_right) / 2

                target    = neckline - (HD - neckline)
                confirmed = close_last < neckline
                patterns.append({
                    "type":        "HeadAndShoulders",
                    "start_idx":   h_idx[0],
                    "end_idx":     h_idx[2],
                    "key_prices":  {"LS": LS, "HD": HD, "RS": RS, "neckline": neckline},
                    "target_price": target,
                    "confirmed":   confirmed,
                    "confidence":  round(1.0 - abs(LS - RS) / (LS + 1e-9) / 0.05, 3),
                    "direction":   "bearish",
                })

    # ── Inverse Head & Shoulders (역헤드앤숄더) ─────────────────────────────
    # HeadAndShoulders의 거울상: 저점 3개 중 가운데(Head)가 가장 낮음.
    if len(swing_low_indices) >= 3 and len(swing_high_indices) >= 2:
        l_idx = [int(swing_low_indices[i]) for i in [-3, -2, -1]]
        LS, HD, RS = lows[l_idx[0]], lows[l_idx[1]], lows[l_idx[2]]

        if HD < LS and HD < RS:
            if abs(LS - RS) / (LS + 1e-9) < 0.05:
                highs_left  = highs[l_idx[0]: l_idx[1] + 1].max()
                highs_right = highs[l_idx[1]: l_idx[2] + 1].max()
                neckline    = (highs_left + highs_right) / 2

                target    = neckline + (neckline - HD)
                confirmed = close_last > neckline
                patterns.append({
                    "type":        "InverseHeadAndShoulders",
                    "start_idx":   l_idx[0],
                    "end_idx":     l_idx[2],
                    "key_prices":  {"LS": LS, "HD": HD, "RS": RS, "neckline": neckline},
                    "target_price": target,
                    "confirmed":   confirmed,
                    "confidence":  round(1.0 - abs(LS - RS) / (LS + 1e-9) / 0.05, 3),
                    "direction":   "bullish",
                })

    # ── Triangle Patterns (삼각수렴) ────────────────────────────────────────
    # 저항선(하향)과 지지선(상향)의 기울기로 삼각형 유형 구분:
    #   Ascending  : 저항선 수평(|slope| ≈ 0) + 지지선 상향 → 매수 편향
    #   Descending : 저항선 하향 + 지지선 수평 → 매도 편향
    #   Symmetrical: 저항선 하향 + 지지선 상향 → 방향 중립 (돌파 방향으로 진입)
    if len(swing_high_indices) >= 2 and len(swing_low_indices) >= 2:
        # 최근 4개 스윙으로 단기 추세선 재계산 (전체 추세선보다 삼각 수렴 탐지에 적합)
        recent_h_idx = swing_high_indices[-min(4, len(swing_high_indices)):]
        recent_l_idx = swing_low_indices[-min(4, len(swing_low_indices)):]

        def _slope_of(indices, values):
            if len(indices) < 2:
                return 0.0
            x = indices.astype(float)
            y = values[indices]
            return float(np.polyfit(x, y, 1)[0])

        res_slope = _slope_of(recent_h_idx, highs)
        sup_slope = _slope_of(recent_l_idx, lows)

        # 기울기 정규화: 봉당 가격 변화 / 현재 가격 (단위 무관 비교)
        res_norm = res_slope / (close_last + 1e-9)
        sup_norm = sup_slope / (close_last + 1e-9)

        flat_threshold = 2e-4  # 봉당 0.02% 이하면 '수평'으로 간주

        tri_type = None
        if abs(res_norm) < flat_threshold and sup_norm > flat_threshold:
            tri_type = "AscendingTriangle"
        elif res_norm < -flat_threshold and abs(sup_norm) < flat_threshold:
            tri_type = "DescendingTriangle"
        elif res_norm < -flat_threshold and sup_norm > flat_threshold:
            tri_type = "SymmetricalTriangle"

        if tri_type is not None:
            start_idx = int(min(recent_h_idx[0], recent_l_idx[0]))
            end_idx   = int(max(recent_h_idx[-1], recent_l_idx[-1]))
            direction = (
                "bullish"  if tri_type == "AscendingTriangle"  else
                "bearish"  if tri_type == "DescendingTriangle" else
                "neutral"
            )
            patterns.append({
                "type":        tri_type,
                "start_idx":   start_idx,
                "end_idx":     end_idx,
                "key_prices":  {
                    "resistance_slope": round(res_slope, 4),
                    "support_slope":    round(sup_slope, 4),
                },
                "target_price": close_last,  # 돌파 방향에 따라 결정
                "confirmed":   False,        # 수렴형 패턴은 돌파 확정이 필요
                "confidence":  0.65,
                "direction":   direction,
            })

    # ── Flag Pattern (깃발형) ────────────────────────────────────────────────
    # 조건:
    #   1. 직전 N봉에서 강한 충격파(Impulse): 5봉 내 10% 이상 급등 또는 급락.
    #   2. 이후 10~20봉의 작은 역방향 채널(깃발): 기울기가 충격파 반대 방향.
    flag_lookback = 30
    if len(df) > flag_lookback:
        sub = df.iloc[-flag_lookback:]
        # 충격파 감지: 최근 5봉 수익률 절댓값 > 10%
        impulse_ret = sub["Close"].pct_change(5).abs()
        if impulse_ret.max() > 0.10:
            # sub 내 위치(0..flag_lookback-1) → df 전체 위치로 변환
            impulse_end_loc_in_sub = int(np.argmax(impulse_ret.values))
            impulse_end_pos = (len(df) - flag_lookback) + impulse_end_loc_in_sub
            flag_close = df["Close"].iloc[impulse_end_pos:].values[:20]
            if len(flag_close) >= 5:
                flag_slope = float(np.polyfit(np.arange(len(flag_close)), flag_close, 1)[0])
                impulse_close = sub["Close"].values
                impulse_slope = float(
                    np.polyfit(np.arange(len(impulse_close)), impulse_close, 1)[0]
                )
                # 충격파 기울기와 깃발 기울기가 반대 방향이면 깃발 패턴
                if impulse_slope * flag_slope < 0:
                    direction = "bullish" if impulse_slope > 0 else "bearish"
                    patterns.append({
                        "type":        "Flag",
                        "start_idx":   max(0, len(df) - flag_lookback),
                        "end_idx":     len(df) - 1,
                        "key_prices":  {
                            "impulse_slope": round(impulse_slope, 4),
                            "flag_slope":    round(flag_slope, 4),
                        },
                        "target_price": close_last + abs(impulse_slope) * 5,
                        "confirmed":   False,
                        "confidence":  0.60,
                        "direction":   direction,
                    })

    return patterns


# ═══════════════════════════════════════════════════════════════════════════════
# 5. 매물대 — Volume Profile
# ═══════════════════════════════════════════════════════════════════════════════

def compute_volume_profile(
    df: pd.DataFrame,
    num_bins: int = VOL_PROFILE_BINS,
) -> Tuple[pd.DataFrame, float]:
    """
    가격대별 누적 거래량을 계산하여 매물대(Volume Profile)와 POC(Point of Control)를 반환한다.

    알고리즘:
      1. 전체 가격 범위(Low~High 최솟값 ~ 최댓값)를 num_bins개 구간으로 분할.
      2. 각 봉(Bar)의 거래량을 그 봉의 [Low, High] 범위가 겹치는 구간에
         비례하여 배분(가중 분배).
         배분 비율 = overlap_length / bar_range
         (bar_range = High - Low. bar_range = 0이면 해당 봉은 건너뜀)
      3. POC(Point of Control): 누적 거래량이 가장 많은 가격 구간의 중심.
      4. Value Area (VAH/VAL): POC에서 위아래로 전체 거래량의 70%를 포함하는 범위.

    Args:
        df:       OHLCV DataFrame
        num_bins: 가격 구간 수 (기본 50)

    Returns:
        (profile_df, poc_price)
        profile_df columns: price_level, volume, is_poc, in_value_area
    """
    min_price = float(df["Low"].min())
    max_price = float(df["High"].max())
    price_range = max_price - min_price

    if price_range <= 0:
        # 데이터 이상 방어
        dummy = pd.DataFrame({
            "price_level": [min_price],
            "volume":      [0.0],
            "is_poc":      [True],
            "in_value_area": [True],
        })
        return dummy, min_price

    # 각 구간의 하단/상단 가격
    bin_edges  = np.linspace(min_price, max_price, num_bins + 1)
    bin_mids   = (bin_edges[:-1] + bin_edges[1:]) / 2
    vol_by_bin = np.zeros(num_bins, dtype=float)

    for _, row in df.iterrows():
        bar_low  = float(row["Low"])
        bar_high = float(row["High"])
        bar_vol  = float(row["Volume"])
        bar_range = bar_high - bar_low

        if bar_range <= 0 or bar_vol == 0:
            # 도지 캔들이나 거래량 0인 봉: 가장 가까운 구간에 전량 배정
            nearest_bin = int(np.argmin(np.abs(bin_mids - (bar_low + bar_high) / 2)))
            vol_by_bin[nearest_bin] += bar_vol
            continue

        # 각 구간과의 겹침 길이 계산
        overlap = np.minimum(bin_edges[1:], bar_high) - np.maximum(bin_edges[:-1], bar_low)
        overlap = np.maximum(overlap, 0.0)

        # 겹침 비율 × 거래량 → 구간별 배분
        vol_by_bin += (overlap / bar_range) * bar_vol

    # POC: 거래량 최대 구간
    poc_bin = int(np.argmax(vol_by_bin))
    poc_price = float(bin_mids[poc_bin])

    # Value Area: POC 중심으로 전체 거래량 70%를 포함하는 최소 구간
    total_vol    = vol_by_bin.sum()
    target_va    = total_vol * 0.70
    va_bins      = {poc_bin}
    accumulated  = vol_by_bin[poc_bin]
    lo, hi       = poc_bin, poc_bin

    while accumulated < target_va:
        lo_next = lo - 1
        hi_next = hi + 1
        lo_vol  = vol_by_bin[lo_next] if lo_next >= 0 else -1
        hi_vol  = vol_by_bin[hi_next] if hi_next < num_bins else -1

        if lo_vol <= 0 and hi_vol <= 0:
            break

        if lo_vol >= hi_vol and lo_next >= 0:
            va_bins.add(lo_next)
            accumulated += lo_vol
            lo = lo_next
        elif hi_next < num_bins:
            va_bins.add(hi_next)
            accumulated += hi_vol
            hi = hi_next
        else:
            break

    profile_df = pd.DataFrame({
        "price_level":   bin_mids,
        "volume":        vol_by_bin,
        "is_poc":        [i == poc_bin for i in range(num_bins)],
        "in_value_area": [i in va_bins for i in range(num_bins)],
    })

    return profile_df, poc_price


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 이평선 대순환 (Moving Average Grand Cycle)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ma_grand_cycle(df: pd.DataFrame) -> Tuple[int, Dict]:
    """
    5일, 20일, 40일 단순이동평균(SMA)의 배열 관계로 현재 장세 국면(1~6)을 판별한다.

    국면 정의 (Weinstein Stage Analysis 변형):
      국면 1 (정배열 · 상승장):  MA5 > MA20 > MA40, 모두 상향 기울기
      국면 2 (상승 후 눌림목):   MA5 < MA20, MA20 > MA40, MA40 상향
      국면 3 (하락 추세 진입):   MA5 < MA20 < MA40, MA40 하향 전환
      국면 4 (역배열 · 하락장):  MA5 < MA20 < MA40, 모두 하향 기울기
      국면 5 (바닥 탐색):        MA5 > MA20, MA20 < MA40, MA40 하향
      국면 6 (눌림 후 반등 초기): MA5 > MA20, MA20 횡보, MA40 여전히 하향

    추가 분석:
      band_width = (MA5 - MA40) / MA40 × 100
      - > +15%: 과매수(단기 급등) — 눌림목 조심
      - < -15%: 과매도(단기 급락) — 반등 가능성
      - ±2% 이내: 강한 수렴(코일) — 방향성 돌파 임박

    기울기 계산: 최근 5봉 기준 변화율(%) — 단기 모멘텀 파악용.

    Returns:
        (phase_number, signals_dict)
    """
    close = df["Close"]

    # pandas_ta SMA 계산 (pandas_ta는 Series 반환)
    ma5  = ta.sma(close, length=MA_FAST)
    ma20 = ta.sma(close, length=MA_MID)
    ma40 = ta.sma(close, length=MA_SLOW)

    # 데이터 부족 시 (MA_SLOW에 최소 MA_SLOW개 봉 필요)
    if ma40 is None or ma40.isna().all():
        return 0, {"error": "데이터 부족: MA40 계산 불가"}

    v5  = float(ma5.iloc[-1])
    v20 = float(ma20.iloc[-1])
    v40 = float(ma40.iloc[-1])

    # 5봉 기울기 (%) = (현재 - 5봉 전) / 5봉 전 × 100
    def _slope5(series: pd.Series) -> float:
        if len(series.dropna()) < 6:
            return 0.0
        prev = float(series.dropna().iloc[-6])
        curr = float(series.dropna().iloc[-1])
        return (curr - prev) / (prev + 1e-9) * 100

    slope5  = _slope5(ma5)
    slope20 = _slope5(ma20)
    slope40 = _slope5(ma40)

    # 국면 판별 (우선순위 순서로 체크)
    phase: int
    phase_name: str

    if v5 > v20 > v40 and slope5 > 0 and slope40 > 0:
        phase, phase_name = 1, "정배열 상승장"
    elif v5 < v20 and v20 > v40 and slope40 > 0:
        phase, phase_name = 2, "상승 후 눌림목"
    elif v5 < v20 < v40 and slope40 < 0 and slope5 < 0:
        if slope5 < slope20 < slope40:  # 모두 하향이면 국면 4
            phase, phase_name = 4, "역배열 하락장"
        else:
            phase, phase_name = 3, "하락 추세 진입"
    elif v5 < v20 < v40 and slope5 < 0 and slope40 < 0:
        phase, phase_name = 4, "역배열 하락장"
    elif v5 > v20 and v20 < v40 and slope40 < 0:
        phase, phase_name = 5, "바닥 반등 시도"
    elif v5 > v20 and slope20 > -0.1 and slope40 < 0:
        phase, phase_name = 6, "눌림 후 반등 초기"
    else:
        phase, phase_name = 0, "혼조 (판별 불가)"

    # 띠(Band Width) 분석
    band_width = (v5 - v40) / (v40 + 1e-9) * 100

    if band_width > MA_BAND_OVEREXTENDED:
        band_signal = "과매수 — 눌림 가능성"
    elif band_width < -MA_BAND_OVEREXTENDED:
        band_signal = "과매도 — 반등 가능성"
    elif abs(band_width) < MA_BAND_COIL:
        band_signal = "수렴 코일 — 방향성 돌파 임박"
    else:
        band_signal = "정상 범위"

    signals = {
        "phase_name":   phase_name,
        "ma5":          round(v5,  2),
        "ma20":         round(v20, 2),
        "ma40":         round(v40, 2),
        "slope_5pct":   round(slope5,  3),
        "slope_20pct":  round(slope20, 3),
        "slope_40pct":  round(slope40, 3),
        "band_width":   round(band_width, 2),
        "band_signal":  band_signal,
        "ma5_series":   ma5,
        "ma20_series":  ma20,
        "ma40_series":  ma40,
    }

    return phase, signals


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 3중 MACD 대순환 (Triple MACD Grand Cycle)
# ═══════════════════════════════════════════════════════════════════════════════

def _ema(series: pd.Series, period: int) -> pd.Series:
    """지수이동평균(EMA). pandas_ta 외부 호출 없이 직접 계산해 커스텀 기간 지원."""
    return series.ewm(span=period, adjust=False).mean()


def _macd_custom(
    close: pd.Series,
    fast:  int,
    slow:  int,
    signal_period: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    커스텀 기간 MACD 계산.

    Returns:
        (macd_line, signal_line, histogram)
    """
    ema_fast   = _ema(close, fast)
    ema_slow   = _ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal_period)
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_triple_macd(df: pd.DataFrame) -> Dict:
    """
    (5-20), (5-40), (20-40) 세 가지 MACD를 동시에 분석하여 추세 합의(Consensus)를 도출한다.

    전략 원리:
      - MACD(5,20): 단기 추세 — 빠르게 반응하나 노이즈 많음
      - MACD(5,40): 중기 추세 — 단기 과반응 필터 역할
      - MACD(20,40): 장기 추세 — 느리지만 신뢰도 높음

    합의 판단:
      TRIPLE_BULL   : 3개 모두 MACD > Signal → 고신뢰 매수
      DUAL_BULL     : 2개 강세 → 신중한 매수
      DUAL_BEAR     : 2개 약세 → 신중한 매도
      TRIPLE_BEAR   : 3개 모두 약세 → 고신뢰 매도
      MIXED         : 불일치 — 속임수 신호 가능성 높음, 관망

    속임수 필터:
      MACD(5,20)은 강세지만 MACD(20,40)이 약세인 경우 → false_signal_risk=True
      (단기 이평이 요동치지만 장기 추세가 아직 역전되지 않은 속임수)

    Returns:
        {
          "macd_5_20":  {"line": Series, "signal": Series, "hist": Series, "bullish": bool},
          "macd_5_40":  { ... },
          "macd_20_40": { ... },
          "consensus":          str,   # TRIPLE_BULL / DUAL_BULL / MIXED / ...
          "false_signal_risk":  bool,
        }
    """
    close = df["Close"]

    def _pack(fast, slow) -> Dict:
        line, sig, hist = _macd_custom(close, fast, slow)
        # 최근 값 기준 강세 여부
        bullish = bool(line.iloc[-1] > sig.iloc[-1]) if not line.empty else False
        return {
            "line":    line,
            "signal":  sig,
            "hist":    hist,
            "bullish": bullish,
        }

    m_5_20  = _pack(5, 20)
    m_5_40  = _pack(5, 40)
    m_20_40 = _pack(20, 40)

    bull_count = sum([m_5_20["bullish"], m_5_40["bullish"], m_20_40["bullish"]])

    if bull_count == 3:
        consensus = "TRIPLE_BULL"
    elif bull_count == 2:
        consensus = "DUAL_BULL"
    elif bull_count == 1:
        consensus = "DUAL_BEAR"
    else:
        consensus = "TRIPLE_BEAR"

    # 속임수: 단기 강세 & 장기 약세
    false_signal_risk = (m_5_20["bullish"] and not m_20_40["bullish"])

    return {
        "macd_5_20":         m_5_20,
        "macd_5_40":         m_5_40,
        "macd_20_40":        m_20_40,
        "consensus":         consensus,
        "false_signal_risk": false_signal_risk,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 8. 일목균형표 (Ichimoku Cloud)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ichimoku(df: pd.DataFrame) -> Dict:
    """
    일목균형표를 계산하고 구름(Kumo) 상태와 가격의 위치를 분석한다.

    구성 요소:
      전환선(Tenkan-sen)  = (N봉 최고가 + N봉 최저가) / 2, N=9
      기준선(Kijun-sen)   = (N봉 최고가 + N봉 최저가) / 2, N=26
      선행스팬A(Senkou A) = (전환선 + 기준선) / 2, 26봉 앞으로 이동
      선행스팬B(Senkou B) = (52봉 최고가 + 52봉 최저가) / 2, 26봉 앞으로 이동
      후행스팬(Chikou)    = 현재 종가를 26봉 뒤로 이동

    판단:
      FULL_BULL: 가격 > 구름 위 + 전환선 > 기준선 + 후행스팬 > 26봉 전 가격
      FULL_BEAR: 가격 < 구름 아래 + 전환선 < 기준선
      NEUTRAL_CONSOLIDATION: 가격이 구름 안에 있음 (횡보·관망)

    pandas_ta ichimoku 반환:
      tuple of (current_df, future_df)
      current_df columns: ISA_{tenkan}, ISB_{kijun}, ITS_{tenkan}, IKS_{kijun}, ICS_{kijun}
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    t = ICHIMOKU_TENKAN
    k = ICHIMOKU_KIJUN
    s = ICHIMOKU_SENKOU

    # pandas_ta ichimoku 반환: (DataFrame, DataFrame) or None
    try:
        ichi_result = ta.ichimoku(high, low, close, tenkan=t, kijun=k, senkou=s, lookahead=False)
    except Exception as e:
        logger.warning("pandas_ta ichimoku 실패: %s", e)
        ichi_result = None

    if ichi_result is None or (isinstance(ichi_result, tuple) and ichi_result[0] is None):
        return {
            "error":    "일목균형표 계산 실패",
            "breakout": "UNKNOWN",
        }

    ichi_df = ichi_result[0] if isinstance(ichi_result, tuple) else ichi_result

    # 컬럼명 추출 (pandas_ta는 버전마다 이름이 미묘하게 다를 수 있어 접두사로 검색)
    def _find_col(prefix: str) -> Optional[pd.Series]:
        for col in ichi_df.columns:
            if col.startswith(prefix):
                return ichi_df[col]
        return None

    tenkan  = _find_col("ITS_")
    kijun   = _find_col("IKS_")
    senkou_a = _find_col("ISA_")
    senkou_b = _find_col("ISB_")
    chikou  = _find_col("ICS_")

    if tenkan is None or kijun is None or senkou_a is None or senkou_b is None:
        # pandas_ta 버전 문제 시 수동 계산으로 폴백
        def _mid(h, l, n):
            return (h.rolling(n).max() + l.rolling(n).min()) / 2

        tenkan   = _mid(high, low, t)
        kijun    = _mid(high, low, k)
        senkou_a = ((tenkan + kijun) / 2).shift(k)
        senkou_b = _mid(high, low, s).shift(k)
        chikou   = close.shift(-k)

    last = -1
    c_last  = float(close.iloc[last])
    t_last  = float(tenkan.iloc[last]) if tenkan is not None else np.nan
    k_last  = float(kijun.iloc[last])  if kijun  is not None else np.nan
    sa_last = float(senkou_a.dropna().iloc[-1]) if senkou_a is not None and not senkou_a.dropna().empty else np.nan
    sb_last = float(senkou_b.dropna().iloc[-1]) if senkou_b is not None and not senkou_b.dropna().empty else np.nan

    cloud_top    = max(sa_last, sb_last) if not (np.isnan(sa_last) or np.isnan(sb_last)) else np.nan
    cloud_bottom = min(sa_last, sb_last) if not (np.isnan(sa_last) or np.isnan(sb_last)) else np.nan
    cloud_bullish = (sa_last > sb_last)  if not (np.isnan(sa_last) or np.isnan(sb_last)) else False

    cloud_thickness_pct = (
        abs(sa_last - sb_last) / (c_last + 1e-9) * 100
        if not (np.isnan(sa_last) or np.isnan(sb_last))
        else 0.0
    )

    # 돌파 상태 판별
    if not np.isnan(cloud_top) and not np.isnan(t_last) and not np.isnan(k_last):
        if c_last > cloud_top and t_last > k_last:
            breakout = "FULL_BULL"
        elif c_last < cloud_bottom and t_last < k_last:
            breakout = "FULL_BEAR"
        elif cloud_bottom <= c_last <= cloud_top:
            breakout = "NEUTRAL_CONSOLIDATION"
        elif c_last > cloud_top:
            breakout = "ABOVE_CLOUD"
        else:
            breakout = "BELOW_CLOUD"
    else:
        breakout = "UNKNOWN"

    # 미래 구름 방향 (26봉 앞): 선행스팬A > B이면 양운(미래 지지), A < B이면 음운(미래 저항)
    future_cloud_bullish = None
    if senkou_a is not None and senkou_b is not None:
        future_sa = senkou_a.iloc[-1] if not senkou_a.empty else np.nan
        future_sb = senkou_b.iloc[-1] if not senkou_b.empty else np.nan
        if not (np.isnan(future_sa) or np.isnan(future_sb)):
            future_cloud_bullish = bool(future_sa > future_sb)

    return {
        "tenkan":               tenkan,
        "kijun":                kijun,
        "senkou_a":             senkou_a,
        "senkou_b":             senkou_b,
        "chikou":               chikou,
        "cloud_bullish":        cloud_bullish,
        "cloud_top":            cloud_top,
        "cloud_bottom":         cloud_bottom,
        "cloud_thickness_pct":  round(cloud_thickness_pct, 2),
        "breakout":             breakout,
        "future_cloud_bullish": future_cloud_bullish,
        "tenkan_last":          round(t_last, 2) if not np.isnan(t_last) else None,
        "kijun_last":           round(k_last, 2) if not np.isnan(k_last) else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 9. 스토캐스틱 + 다이버전스 (Stochastic & Divergence)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_stochastic(
    df: pd.DataFrame,
    swing_high_indices: np.ndarray,
    swing_low_indices:  np.ndarray,
    k_period:  int = 14,
    d_period:  int = 3,
    smooth_k:  int = 3,
) -> Dict:
    """
    Fast/Slow Stochastic Oscillator를 계산하고 가격-지표 다이버전스(역행)를 탐지한다.

    계산 방식:
      Fast %K = (Close - Lowest_Low_N) / (Highest_High_N - Lowest_Low_N) × 100
      Fast %D = Fast %K의 D-period SMA
      Slow %K = Fast %D (= Fast %K의 스무딩)
      Slow %D = Slow %K의 D-period SMA

    다이버전스 탐지 (속임수 트랩 감지):
      강세 다이버전스(Bullish Divergence):
        - 가격: 최근 스윙 저점이 이전 저점보다 낮음 (Lower Low)
        - 스토캐스틱: 해당 저점의 %K 값이 이전보다 높음 (Higher Low)
        → 하락 모멘텀 약화, 반등 신호. 공매도 트랩 가능성.

      약세 다이버전스(Bearish Divergence):
        - 가격: 최근 스윙 고점이 이전 고점보다 높음 (Higher High)
        - 스토캐스틱: 해당 고점의 %K 값이 이전보다 낮음 (Lower High)
        → 상승 모멘텀 약화, 조정 신호. 매수 트랩 가능성.

    Returns:
        {
          "fast_k": Series, "fast_d": Series,
          "slow_k": Series, "slow_d": Series,
          "overbought": bool,  # Slow %K > 80
          "oversold":   bool,  # Slow %K < 20
          "divergence": "bullish_divergence" | "bearish_divergence" | "none",
        }
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    # pandas_ta stoch: STOCHk_{k}_{d}_{smooth_k}, STOCHd_{k}_{d}_{smooth_k}
    stoch_df = ta.stoch(high, low, close, k=k_period, d=d_period, smooth_k=smooth_k)

    if stoch_df is None or stoch_df.empty:
        # 수동 계산 폴백
        low_n  = low.rolling(k_period).min()
        high_n = high.rolling(k_period).max()
        fast_k_raw = (close - low_n) / (high_n - low_n + 1e-9) * 100
        fast_k = fast_k_raw.rolling(smooth_k).mean()
        fast_d = fast_k.rolling(d_period).mean()
        slow_k = fast_d
        slow_d = slow_k.rolling(d_period).mean()
    else:
        cols = stoch_df.columns.tolist()
        # 컬럼 자동 탐색 (STOCHk_, STOCHd_ 접두사)
        k_col = next((c for c in cols if c.startswith("STOCHk")), None)
        d_col = next((c for c in cols if c.startswith("STOCHd")), None)

        slow_k = stoch_df[k_col] if k_col else pd.Series(dtype=float)
        slow_d = stoch_df[d_col] if d_col else pd.Series(dtype=float)

        # Fast: smooth_k=1로 재계산
        low_n  = low.rolling(k_period).min()
        high_n = high.rolling(k_period).max()
        fast_k = (close - low_n) / (high_n - low_n + 1e-9) * 100
        fast_d = fast_k.rolling(d_period).mean()

    sk_last = float(slow_k.dropna().iloc[-1]) if not slow_k.dropna().empty else 50.0
    overbought = sk_last > 80
    oversold   = sk_last < 20

    # ── 다이버전스 탐지 ──────────────────────────────────────────────────────
    divergence = "none"

    stoch_values = slow_k.values

    if len(swing_low_indices) >= 2:
        l1 = int(swing_low_indices[-2])
        l2 = int(swing_low_indices[-1])
        price_l1 = float(df["Low"].iloc[l1])
        price_l2 = float(df["Low"].iloc[l2])

        if l2 < len(stoch_values) and l1 < len(stoch_values):
            stoch_l1 = float(stoch_values[l1]) if not np.isnan(stoch_values[l1]) else np.nan
            stoch_l2 = float(stoch_values[l2]) if not np.isnan(stoch_values[l2]) else np.nan

            # 강세 다이버전스: 가격 LowerLow, 지표 HigherLow
            if (not np.isnan(stoch_l1) and not np.isnan(stoch_l2)
                    and price_l2 < price_l1 and stoch_l2 > stoch_l1):
                divergence = "bullish_divergence"

    if divergence == "none" and len(swing_high_indices) >= 2:
        h1 = int(swing_high_indices[-2])
        h2 = int(swing_high_indices[-1])
        price_h1 = float(df["High"].iloc[h1])
        price_h2 = float(df["High"].iloc[h2])

        if h2 < len(stoch_values) and h1 < len(stoch_values):
            stoch_h1 = float(stoch_values[h1]) if not np.isnan(stoch_values[h1]) else np.nan
            stoch_h2 = float(stoch_values[h2]) if not np.isnan(stoch_values[h2]) else np.nan

            # 약세 다이버전스: 가격 HigherHigh, 지표 LowerHigh
            if (not np.isnan(stoch_h1) and not np.isnan(stoch_h2)
                    and price_h2 > price_h1 and stoch_h2 < stoch_h1):
                divergence = "bearish_divergence"

    return {
        "fast_k":    fast_k,
        "fast_d":    fast_d,
        "slow_k":    slow_k,
        "slow_d":    slow_d,
        "last_slow_k":  round(sk_last, 2),
        "overbought":   overbought,
        "oversold":     oversold,
        "divergence":   divergence,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 10. 터틀 트레이딩 신호 (Turtle Trading Signals)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_turtle_signals(df: pd.DataFrame) -> Dict:
    """
    리처드 데니스(Richard Dennis)의 오리지널 터틀 룰을 구현한다.

    System 1 — 20일 고가 돌파 (단기 진입):
      전일 20일 최고가(rolling max)보다 오늘 종가가 높으면 매수 신호.
      ※ look-ahead bias 방지: shift(1) 적용 (전일 고가 기준)

    System 2 — 55일 고가 돌파 (장기 추세 확인 진입):
      더 강력한 신호. 대형 추세의 시작을 나타냄.

    청산 신호 — 10일 저가 이탈:
      현재 종가가 전일 10일 최저가 아래로 떨어지면 청산.

    S파동(S-Wave) 단계 분석:
      Stage 1 — 수렴(Accumulation):  20일 범위 내 가격 움직임
      Stage 2 — 돌파(Breakout):      20일 고가 경신 + 거래량 1.5배↑
      Stage 3 — 추세 가속(Extension): 55일 고가 경신

    거래량 확인:
      당일 거래량 > 20일 평균거래량 × 1.5 이면 거래량 뒷받침 있는 신호.

    Returns:
        {
          "entry_20": bool, "entry_55": bool, "exit_10": bool,
          "high_20d": float, "high_55d": float, "low_10d": float,
          "s_wave_stage": str,
          "volume_confirmed": bool,
        }
    """
    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    # look-ahead bias 방지: .shift(1) → 전일까지의 rolling 값
    high_20d = float(high.rolling(20).max().shift(1).iloc[-1])
    high_55d = float(high.rolling(55).max().shift(1).iloc[-1])
    low_10d  = float(low.rolling(10).min().shift(1).iloc[-1])
    close_last = float(close.iloc[-1])

    entry_20 = close_last > high_20d
    entry_55 = close_last > high_55d
    exit_10  = close_last < low_10d

    # 거래량 확인
    vol_avg_20 = float(volume.rolling(20).mean().iloc[-1])
    vol_last   = float(volume.iloc[-1])
    volume_confirmed = vol_last > vol_avg_20 * 1.5

    # S파동 단계
    if entry_55:
        s_wave_stage = "Stage 3: 추세 가속 (55일 돌파)"
    elif entry_20 and volume_confirmed:
        s_wave_stage = "Stage 2: 돌파 (20일 + 거래량 확인)"
    elif entry_20:
        s_wave_stage = "Stage 2: 돌파 (20일, 거래량 미확인)"
    else:
        s_wave_stage = "Stage 1: 수렴 대기"

    return {
        "entry_20":         entry_20,
        "entry_55":         entry_55,
        "exit_10":          exit_10,
        "high_20d":         round(high_20d, 2),
        "high_55d":         round(high_55d, 2),
        "low_10d":          round(low_10d, 2),
        "vol_avg_20":       round(vol_avg_20, 0),
        "vol_last":         round(vol_last, 0),
        "s_wave_stage":     s_wave_stage,
        "volume_confirmed": volume_confirmed,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 11. ATR 기반 자금관리 (Position Sizing — Turtle Money Management)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_position_size(
    df: pd.DataFrame,
    total_assets: float,
    risk_pct:           float = RISK_PCT_PER_TRADE,
    atr_period:         int   = ATR_PERIOD,
    atr_multiplier_stop: float = ATR_STOP_MULTIPLIER,
) -> Dict:
    """
    터틀 트레이딩의 자금관리 공식: 절대 파산하지 않는 포지션 크기를 계산한다.

    핵심 공식:
      ATR(N) = N일 평균 실제 변동폭(Average True Range)
      1 Unit = (총 자산 × 리스크 비율) / ATR
             = 1% 리스크 기준: 주가가 1 ATR 이동 시 손실 = 총 자산의 1%

    손절매(Trailing Stop):
      매수가 - 2 × ATR
      → 2 ATR 하락 시 손실 = 총 자산의 2% (최대 허용 손실)

    터틀 룰: 동일 시장에 최대 4 Unit까지만 보유 가능.
      4 Unit × 2% = 최대 총 자산 8% 노출.

    Args:
        df:           OHLCV DataFrame
        total_assets: 총 시드머니 (단위: 원 또는 달러)
        risk_pct:     1 Unit당 리스크 비율 (기본 1% = 0.01)
        atr_period:   ATR 계산 기간 (기본 20일)
        atr_multiplier_stop: 손절 ATR 배수 (기본 2배)

    Returns:
        {
          "atr_20":          float,  # 현재 ATR
          "unit_shares":     int,    # 매수 가능 수량 (1 Unit)
          "position_value":  float,  # 1 Unit 포지션 금액
          "position_pct":    float,  # 총 자산 대비 비율 (%)
          "trailing_stop":   float,  # 2N 손절가
          "max_units":       int,    # 터틀 룰 최대 유닛 수 (4)
          "max_exposure":    float,  # 최대 4 Unit 투자 금액
          "risk_per_unit_won": float,  # 1 Unit 보유 시 ATR 1회 손실 금액
        }
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    # ATR 계산 (pandas_ta)
    atr_series = ta.atr(high, low, close, length=atr_period)

    if atr_series is None or atr_series.dropna().empty:
        # 수동 TR 폴백
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr_series = tr.rolling(atr_period).mean()

    atr = float(atr_series.dropna().iloc[-1])
    current_price = float(close.iloc[-1])

    if atr <= 0:
        atr = current_price * 0.02  # 방어: ATR이 0이면 가격의 2%로 대체

    # 1 Unit = (총 자산 × 리스크%) / ATR
    # → 이 수량을 매수하면, 가격이 1 ATR 하락 시 손실 = 총 자산 × 리스크%
    risk_amount    = total_assets * risk_pct
    unit_shares    = max(1, int(risk_amount / atr))
    position_value = unit_shares * current_price
    position_pct   = position_value / total_assets * 100

    # 2N 손절선: 매수 후 2 ATR 하락 시 청산
    trailing_stop = current_price - (atr_multiplier_stop * atr)

    max_units    = 4
    max_exposure = unit_shares * max_units * current_price

    return {
        "atr_20":            round(atr, 2),
        "unit_shares":       unit_shares,
        "position_value":    round(position_value, 0),
        "position_pct":      round(position_pct, 2),
        "trailing_stop":     round(trailing_stop, 2),
        "max_units":         max_units,
        "max_exposure":      round(max_exposure, 0),
        "risk_per_unit_won": round(unit_shares * atr, 0),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 12. 내재가치 산출 (Intrinsic Value — Benjamin Graham 변형)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_intrinsic_value(
    ticker: str,
    current_price: float,
) -> Tuple[Optional[float], Optional[float]]:
    """
    적정가치 = [(BPS × 1) + (EPS × 1.5)] / 2.5

    출처: 한국 가치투자 실전 공식 (Benjamin Graham 변형)
      BPS(주당순자산): 청산가치의 1배 — 최소한의 안전마진
      EPS(주당순이익): 수익가치에 1.5배 프리미엄 — 수익 창출력 반영
      2.5 = 가중평균 분모 (BPS 가중치 1 + EPS 가중치 1.5)

    이격도(discount_pct):
      양수 → 주가가 내재가치보다 낮음 (저평가, 매수 기회)
      음수 → 주가가 내재가치보다 높음 (고평가)

    Args:
        ticker:        yfinance 티커 ('005930.KS', 'NVDA')
        current_price: 현재 주가

    Returns:
        (intrinsic_value, discount_pct)
        EPS < 0 (적자 기업)이면 (None, None)
    """
    try:
        info = yf.Ticker(ticker).info

        # yfinance 필드명: bookValue (BPS), trailingEps (EPS)
        bps = info.get("bookValue", None)
        eps = info.get("trailingEps", None)

        if bps is None or eps is None:
            logger.debug("BPS/EPS 미조회: %s", ticker)
            return None, None

        bps = float(bps)
        eps = float(eps)

        if eps < 0:
            # 적자 기업: 공식 적용 불가
            logger.debug("EPS < 0 (적자 기업): %s, EPS=%.2f", ticker, eps)
            return None, None

        intrinsic = (bps * 1.0 + eps * 1.5) / 2.5

        if intrinsic <= 0:
            return None, None

        discount_pct = (intrinsic - current_price) / intrinsic * 100

        return round(intrinsic, 2), round(discount_pct, 2)

    except Exception as exc:
        logger.warning("내재가치 산출 실패 (%s): %s", ticker, exc)
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# 13. 오케스트레이터 (Master Analyze Function)
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_overall_score(
    ma_phase:        int,
    triple_macd:     Dict,
    ichimoku:        Dict,
    turtle_signals:  Dict,
    stochastic:      Dict,
    patterns:        List[Dict],
    intrinsic_discount_pct: Optional[float],
) -> Tuple[float, str]:
    """
    종합 강세 점수(0~100)를 계산하고 매매 신호를 도출한다.

    가중치 설계 원칙:
      - 추세 지속성(이평, MACD, 일목): 55점 배분 → 추세추종 시스템의 핵심
      - 모멘텀/진입 타이밍(터틀, 스토캐스틱): 25점 → 진입 시점 정교화
      - 가치/패턴 확인(내재가치, 패턴): 20점 → 안전마진 및 형태 확인
    """
    score = 0.0

    # ── 이평선 대순환 (20점) ───────────────────────────────────────────────
    # 국면 1(정배열 상승) → 20점, 국면 2(눌림목) → 10점, 나머지 → 0점
    if ma_phase == 1:
        score += 20.0
    elif ma_phase == 2:
        score += 10.0
    elif ma_phase == 6:
        score += 5.0

    # ── 3중 MACD (20점) ────────────────────────────────────────────────────
    consensus = triple_macd.get("consensus", "MIXED")
    if consensus == "TRIPLE_BULL":
        score += 20.0
    elif consensus == "DUAL_BULL" and not triple_macd.get("false_signal_risk", True):
        score += 12.0
    elif consensus == "DUAL_BULL":
        score += 6.0

    # ── 일목균형표 (15점) ──────────────────────────────────────────────────
    ichi_breakout = ichimoku.get("breakout", "UNKNOWN")
    if ichi_breakout == "FULL_BULL":
        score += 15.0
    elif ichi_breakout == "ABOVE_CLOUD":
        score += 8.0
    elif ichi_breakout == "NEUTRAL_CONSOLIDATION":
        score += 3.0

    # 미래 구름 양운(양봉 구름) 추가 가점
    if ichimoku.get("future_cloud_bullish"):
        score += 3.0

    # ── 터틀 진입 신호 (15점) ─────────────────────────────────────────────
    if turtle_signals.get("entry_55") and turtle_signals.get("volume_confirmed"):
        score += 15.0
    elif turtle_signals.get("entry_55"):
        score += 10.0
    elif turtle_signals.get("entry_20") and turtle_signals.get("volume_confirmed"):
        score += 7.0
    elif turtle_signals.get("entry_20"):
        score += 4.0

    # 청산 신호 시 감점
    if turtle_signals.get("exit_10"):
        score -= 10.0

    # ── 스토캐스틱 다이버전스 (10점) ──────────────────────────────────────
    divergence = stochastic.get("divergence", "none")
    if divergence == "bullish_divergence":
        score += 10.0
    elif divergence == "bearish_divergence":
        score -= 8.0

    # 과매도 → 반등 기대 (소폭 가점)
    if stochastic.get("oversold"):
        score += 3.0
    if stochastic.get("overbought"):
        score -= 3.0

    # ── 차트 패턴 (10점) ──────────────────────────────────────────────────
    for p in patterns:
        if p.get("confirmed") and p.get("direction") == "bullish":
            score += 10.0 * p.get("confidence", 0.5)
            break  # 가장 최근 확정 강세 패턴 하나만 반영
        elif p.get("confirmed") and p.get("direction") == "bearish":
            score -= 8.0 * p.get("confidence", 0.5)
            break

    # ── 내재가치 저평가 (10점) ─────────────────────────────────────────────
    if intrinsic_discount_pct is not None:
        if intrinsic_discount_pct >= 30:
            score += 10.0
        elif intrinsic_discount_pct >= 20:
            score += 7.0
        elif intrinsic_discount_pct >= 10:
            score += 4.0
        elif intrinsic_discount_pct < -20:
            score -= 5.0

    # 최종 점수를 0~100 범위로 클리핑
    score = float(np.clip(score, 0.0, 100.0))

    # 매매 신호 결정
    if score >= 80:
        signal = "STRONG_BUY"
    elif score >= 60:
        signal = "BUY"
    elif score >= 40:
        signal = "HOLD"
    elif score >= 20:
        signal = "SELL"
    else:
        signal = "STRONG_SELL"

    return score, signal


# ═══════════════════════════════════════════════════════════════════════════════
# 13.5. 거래량 신호 (Volume Confirmation / Deception Detection)
# ═══════════════════════════════════════════════════════════════════════════════

# 거래량 분류 코드 (UI 시각화 시 동일 키로 색상 매핑)
VOL_HEALTHY_UP    = "HEALTHY_UP"      # 가격↑ + 거래량↑ → 진성 상승
VOL_SUSPICIOUS_UP = "SUSPICIOUS_UP"   # 가격↑ + 거래량↓ → 속임수 상승(추세 약화)
VOL_HEAVY_SELL    = "HEAVY_SELL"      # 가격↓ + 거래량↑ → 매도세 강함
VOL_LIGHT_DOWN    = "LIGHT_DOWN"      # 가격↓ + 거래량↓ → 가벼운 조정
VOL_NEUTRAL       = "NEUTRAL"         # 변화 미미


def _classify_bar(pct_chg: float, vol_ratio: float) -> str:
    """단일 봉의 (수익률, 거래량/평균) 조합을 분류."""
    if abs(pct_chg) < 0.001:
        return VOL_NEUTRAL
    if pct_chg > 0:
        return VOL_HEALTHY_UP if vol_ratio >= 1.0 else VOL_SUSPICIOUS_UP
    else:
        return VOL_HEAVY_SELL if vol_ratio >= 1.0 else VOL_LIGHT_DOWN


def compute_volume_signals(
    df:           pd.DataFrame,
    lookback:     int = 5,
    avg_window:   int = 20,
    climax_mult:  float = 2.5,
    dryup_mult:   float = 0.4,
    breakout_mult:float = 1.5,
) -> Dict:
    """
    거래량 기반 신호 — 진성 추세 vs 속임수(False Move) 판별.

    분석 항목:
      1) 일자별 분류 (HEALTHY_UP / SUSPICIOUS_UP / HEAVY_SELL / LIGHT_DOWN / NEUTRAL)
      2) OBV(On-Balance Volume)와 가격 다이버전스(최근 lookback*4 봉)
      3) Climax Volume (평균의 climax_mult 배 이상 + 큰 봉)
      4) Volume Dry-up (평균의 dryup_mult 이하 + 좁은 박스 → 돌파 임박)
      5) 20일 신고가 돌파 시 거래량 동반 여부 (진성/가짜 돌파)
      6) 종합 속임수 경고 메시지

    Returns
    -------
    Dict
        classifications:  pd.Series (df 길이, 분류 코드)
        vol_ratio:        pd.Series (df 길이, 거래량/avg_window 평균)
        latest:           dict {bar_class, pct_chg, vol_ratio, date}
        obv:              pd.Series
        obv_divergence:   "bullish_divergence" | "bearish_divergence" | "none"
        climax:           {is_climax, type, vol_ratio} | None
        dry_up:           {is_dryup, days, range_pct} | None
        breakout:         {triggered, confirmed, vol_ratio} | None
        recent_summary:   {healthy_up, suspicious_up, heavy_sell, light_down, neutral} (최근 lookback)
        deceit_score:     -1 ~ +1 (양수=진성/강세, 음수=속임수/약세)
        warnings:         List[str]
    """
    out: Dict = {
        "classifications": pd.Series(index=df.index, dtype=object),
        "vol_ratio":       pd.Series(index=df.index, dtype=float),
        "latest":          {},
        "obv":             pd.Series(dtype=float),
        "obv_divergence":  "none",
        "climax":          None,
        "dry_up":          None,
        "breakout":        None,
        "recent_summary":  {},
        "deceit_score":    0.0,
        "warnings":        [],
    }

    if "Volume" not in df.columns or len(df) < avg_window + 2:
        return out

    pct_chg = df["Close"].pct_change().fillna(0.0)
    vol_avg = df["Volume"].rolling(avg_window).mean().replace(0, np.nan)
    vol_ratio = (df["Volume"] / vol_avg).fillna(1.0)

    classifications = pd.Series(
        [_classify_bar(p, v) for p, v in zip(pct_chg.values, vol_ratio.values)],
        index=df.index,
    )

    # ── OBV 계산 ──────────────────────────────────────────────────────────
    obv_delta = np.where(pct_chg > 0,  df["Volume"],
                np.where(pct_chg < 0, -df["Volume"], 0.0))
    obv = pd.Series(np.cumsum(obv_delta), index=df.index)

    # ── OBV 다이버전스 (최근 N봉의 가격/OBV 신고가 비교) ──────────────────
    div_window = min(len(df) - 1, max(20, lookback * 4))
    sub = df.iloc[-div_window:]
    sub_obv = obv.iloc[-div_window:]
    obv_divergence = "none"
    if len(sub) >= 10:
        # 가격 신고가지만 OBV는 직전 고점 미달 → 약세 다이버전스
        price_max_idx = int(sub["Close"].values.argmax())
        obv_max_idx   = int(sub_obv.values.argmax())
        if price_max_idx >= len(sub) - 3 and obv_max_idx < len(sub) - 5:
            obv_divergence = "bearish_divergence"
        # 가격 신저가지만 OBV는 직전 저점 위 → 강세 다이버전스
        price_min_idx = int(sub["Close"].values.argmin())
        obv_min_idx   = int(sub_obv.values.argmin())
        if price_min_idx >= len(sub) - 3 and obv_min_idx < len(sub) - 5:
            obv_divergence = "bullish_divergence"

    # ── 최근 봉 정보 ──────────────────────────────────────────────────────
    last_class = str(classifications.iloc[-1])
    last_ratio = float(vol_ratio.iloc[-1])
    last_chg   = float(pct_chg.iloc[-1])
    out["latest"] = {
        "bar_class": last_class,
        "pct_chg":   round(last_chg * 100, 2),
        "vol_ratio": round(last_ratio, 2),
        "date":      str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1]),
    }

    # ── Climax (평균의 climax_mult배 이상 + |봉| > 평균 ATR%) ─────────────
    body_pct = abs(last_chg)
    avg_body = float(pct_chg.abs().rolling(avg_window).mean().iloc[-1] or 0.0)
    if last_ratio >= climax_mult and body_pct >= max(avg_body * 1.5, 0.02):
        out["climax"] = {
            "is_climax": True,
            "type": "buying_climax" if last_chg > 0 else "selling_climax",
            "vol_ratio": round(last_ratio, 2),
        }

    # ── Volume Dry-up (최근 5봉 평균 거래량 비율이 dryup_mult 이하 + 좁은 박스) ──
    recent_vol_ratio = float(vol_ratio.iloc[-lookback:].mean())
    recent_close = df["Close"].iloc[-lookback:]
    range_pct = float((recent_close.max() - recent_close.min()) / recent_close.mean()) if recent_close.mean() else 0.0
    if recent_vol_ratio <= dryup_mult and range_pct <= 0.04:
        out["dry_up"] = {
            "is_dryup": True,
            "days": lookback,
            "range_pct": round(range_pct * 100, 2),
        }

    # ── 20일 신고가 돌파 + 거래량 확인 ────────────────────────────────────
    high_20 = float(df["High"].iloc[-21:-1].max()) if len(df) > 21 else float(df["High"].iloc[:-1].max())
    last_close = float(df["Close"].iloc[-1])
    if last_close > high_20 * 1.001:  # 0.1% 이상 진성 돌파
        out["breakout"] = {
            "triggered": True,
            "confirmed": last_ratio >= breakout_mult,
            "vol_ratio": round(last_ratio, 2),
        }

    # ── 최근 lookback 봉 분류 요약 ────────────────────────────────────────
    recent_classes = classifications.iloc[-lookback:]
    summary = {
        VOL_HEALTHY_UP:    int((recent_classes == VOL_HEALTHY_UP).sum()),
        VOL_SUSPICIOUS_UP: int((recent_classes == VOL_SUSPICIOUS_UP).sum()),
        VOL_HEAVY_SELL:    int((recent_classes == VOL_HEAVY_SELL).sum()),
        VOL_LIGHT_DOWN:    int((recent_classes == VOL_LIGHT_DOWN).sum()),
        VOL_NEUTRAL:       int((recent_classes == VOL_NEUTRAL).sum()),
    }
    out["recent_summary"] = summary

    # ── 속임수/진성 종합 점수 (-1 ~ +1) ──────────────────────────────────
    score = 0.0
    score += summary[VOL_HEALTHY_UP]    * 0.20
    score -= summary[VOL_SUSPICIOUS_UP] * 0.15  # 가짜 상승 = 약세 가산
    score -= summary[VOL_HEAVY_SELL]    * 0.20
    score += summary[VOL_LIGHT_DOWN]    * 0.10  # 거래량 없는 하락 = 반등 여지
    if obv_divergence == "bullish_divergence":
        score += 0.30
    elif obv_divergence == "bearish_divergence":
        score -= 0.30
    if out["breakout"] and out["breakout"]["triggered"]:
        score += 0.30 if out["breakout"]["confirmed"] else -0.30
    if out["dry_up"]:
        score += 0.10  # 변동성 수축 → 다음 방향성 돌파(중립적 가산)
    score = float(np.clip(score, -1.0, 1.0))

    # ── 경고/메시지 ───────────────────────────────────────────────────────
    warns: List[str] = []
    if obv_divergence == "bearish_divergence":
        warns.append("⚠️ 가격 신고가 vs OBV 미달 — 약세 다이버전스(상승 속임수 가능)")
    if obv_divergence == "bullish_divergence":
        warns.append("✅ 가격 신저가 vs OBV 상승 — 강세 다이버전스(하락 마무리 신호)")
    if last_class == VOL_SUSPICIOUS_UP:
        warns.append(f"⚠️ 최근 봉: 거래량 없는 상승 (거래량 {last_ratio:.2f}× 평균) — 추세 약화 가능")
    elif last_class == VOL_HEALTHY_UP and last_ratio >= 1.3:
        warns.append(f"✅ 최근 봉: 거래량 동반 상승 ({last_ratio:.2f}× 평균) — 진성 상승 가능성")
    elif last_class == VOL_HEAVY_SELL:
        warns.append(f"⚠️ 최근 봉: 거래량 동반 하락 ({last_ratio:.2f}× 평균) — 매도세 강함")
    elif last_class == VOL_LIGHT_DOWN:
        warns.append(f"ℹ️ 최근 봉: 거래량 없는 하락 ({last_ratio:.2f}× 평균) — 일시 조정")
    if out["climax"]:
        kind = "매수 클라이맥스(단기 고점 가능)" if out["climax"]["type"] == "buying_climax" else "매도 클라이맥스(단기 저점 가능)"
        warns.append(f"⚡ {kind} — 거래량 {last_ratio:.1f}× 폭발")
    if out["dry_up"]:
        warns.append(f"💤 거래량 고갈({recent_vol_ratio:.2f}× 평균) — 방향성 돌파 임박")
    if out["breakout"]:
        if out["breakout"]["confirmed"]:
            warns.append(f"🚀 20일 고가 돌파 + 거래량 {last_ratio:.2f}× 동반 — 진성 돌파")
        else:
            warns.append(f"🎭 20일 고가 돌파했으나 거래량 {last_ratio:.2f}× 미달 — 가짜 돌파 의심")

    out.update({
        "classifications": classifications,
        "vol_ratio":       vol_ratio,
        "obv":             obv,
        "obv_divergence":  obv_divergence,
        "deceit_score":    round(score, 3),
        "warnings":        warns,
    })
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# 14. 향후 방향성 예측 (Forecast)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_forecast(
    df:            pd.DataFrame,
    ichimoku:      Dict,
    triple_macd:   Dict,
    trendlines:    Dict,
    patterns:      List[Dict],
    fib_levels:    Dict,
    position_size: Dict,
    ma_phase:      int,
    overall_score: float,
    ml_proba:      Optional[float] = None,
    volume_signals: Optional[Dict] = None,
    short_horizon: int = 5,
    mid_horizon:   int = 20,
) -> Dict:
    """
    여러 신호를 가중 합산해 단기/중기 가격 시나리오와 핵심 가격대를 산출.

    가중치(±):
      - 일목 미래 구름(future_cloud_bullish): ±25
      - MACD 3중 합의:                       ±25
      - 추세선 기울기 평균(저항+지지):        ±15
      - 이평 국면(1/2 강세, 4/5 약세):        ±10
      - 가장 신뢰도 높은 확정 패턴:           ±15
      - ML 5일후 상승확률:                   ±25 (있을 때만)

    Returns
    -------
    Dict with keys:
        direction, confidence, short_term, mid_term, key_levels, rationale, ml_proba
    """
    close_last = float(df["Close"].iloc[-1])
    atr        = float(position_size.get("atr_20") or 0.0)
    if atr <= 0:
        # ATR이 0이면 표준편차로 fallback
        atr = float(df["Close"].pct_change().rolling(20).std().iloc[-1] * close_last) or close_last * 0.02

    rationale: List[str] = []
    score = 0.0
    weight_total = 0.0

    # ── 1) 일목 미래 구름 ────────────────────────────────────────────────
    fcb = ichimoku.get("future_cloud_bullish")
    if fcb is True:
        score += 25; rationale.append("일목 미래구름: 양운(26봉 앞 지지)")
    elif fcb is False:
        score -= 25; rationale.append("일목 미래구름: 음운(26봉 앞 저항)")
    if fcb is not None:
        weight_total += 25

    # ── 2) MACD 3중 합의 ─────────────────────────────────────────────────
    consensus = triple_macd.get("consensus", "")
    cons_map = {"TRIPLE_BULL": 25, "DUAL_BULL": 12, "MIXED": 0,
                "DUAL_BEAR": -12, "TRIPLE_BEAR": -25}
    if consensus in cons_map:
        s = cons_map[consensus]
        if triple_macd.get("false_signal_risk") and s > 0:
            s = int(s * 0.6)
        score += s
        weight_total += 25
        rationale.append(f"MACD 합의: {consensus}"
                         + (" (속임수 위험↓ 가중)" if triple_macd.get("false_signal_risk") and s > 0 else ""))

    # ── 3) 추세선 기울기 평균 ────────────────────────────────────────────
    res_slope = (trendlines.get("resistance") or {}).get("slope")
    sup_slope = (trendlines.get("support")    or {}).get("slope")
    slopes = [s for s in (res_slope, sup_slope) if s is not None]
    if slopes:
        avg_slope = float(np.mean(slopes))
        # 종가 대비 일일 변화율로 정규화 → -1~+1로 스케일
        norm = max(-1.0, min(1.0, avg_slope / (close_last * 0.005 + 1e-9)))
        score += 15 * norm
        weight_total += 15
        if norm > 0.2:
            rationale.append(f"추세선 평균 기울기 상향(+{avg_slope:.3f}/봉)")
        elif norm < -0.2:
            rationale.append(f"추세선 평균 기울기 하향({avg_slope:.3f}/봉)")
        else:
            rationale.append("추세선 기울기 거의 수평")

    # ── 4) 이평 국면 ─────────────────────────────────────────────────────
    if ma_phase in (1, 2):
        score += 10; rationale.append(f"이평 국면 {ma_phase} (정배열·강세권)")
        weight_total += 10
    elif ma_phase in (4, 5):
        score -= 10; rationale.append(f"이평 국면 {ma_phase} (와해/역배열 진입)")
        weight_total += 10
    else:
        weight_total += 10  # 중립도 분모에 반영

    # ── 5) 가장 신뢰도 높은 확정 패턴 ────────────────────────────────────
    confirmed = [p for p in patterns if p.get("confirmed")]
    if confirmed:
        best = max(confirmed, key=lambda p: p.get("confidence", 0))
        d = best.get("direction", "neutral")
        c = best.get("confidence", 0.5)
        if d == "bullish":
            score += 15 * c; rationale.append(f"확정 패턴: {best.get('type')} (강세, {c:.0%})")
        elif d == "bearish":
            score -= 15 * c; rationale.append(f"확정 패턴: {best.get('type')} (약세, {c:.0%})")
        weight_total += 15

    # ── 6) ML 확률(있을 때만) ────────────────────────────────────────────
    if ml_proba is not None:
        # 0.5 중심으로 ±25 매핑
        score += (ml_proba - 0.5) * 50
        weight_total += 25
        rationale.append(f"ML 5일후 상승확률: {ml_proba:.1%}")

    # ── 7) 거래량 신호 (있을 때) ─────────────────────────────────────────
    if volume_signals:
        d_score = float(volume_signals.get("deceit_score", 0.0) or 0.0)
        if abs(d_score) > 1e-6:
            score += d_score * 20  # ±20 가중
            weight_total += 20
            obv_div = volume_signals.get("obv_divergence", "none")
            last_class = (volume_signals.get("latest") or {}).get("bar_class", "")
            tag = f"거래량({last_class})"
            if obv_div != "none":
                tag += f" + OBV {obv_div}"
            rationale.append(f"{tag} → 진성/속임수 점수 {d_score:+.2f}")

    # ── 정규화 (-1~+1) ──────────────────────────────────────────────────
    bias_raw = score / weight_total if weight_total > 0 else 0.0
    bias_raw = float(np.clip(bias_raw, -1.0, 1.0))

    if bias_raw >= 0.25:
        direction = "bullish"
    elif bias_raw <= -0.25:
        direction = "bearish"
    else:
        direction = "neutral"

    confidence = abs(bias_raw)

    # ── 시나리오 가격범위 (ATR × √horizon, drift = bias_raw × ATR/봉) ────
    def _scenario(days: int) -> Dict:
        sigma = atr * math.sqrt(days)
        drift = bias_raw * atr * days * 0.5  # bias 방향 드리프트
        mid   = close_last + drift
        low   = close_last + drift - sigma
        high  = close_last + drift + sigma
        return {
            "days": days,
            "bias": direction,
            "low":  round(float(low), 2),
            "mid":  round(float(mid), 2),
            "high": round(float(high), 2),
        }

    short_term = _scenario(short_horizon)
    mid_term   = _scenario(mid_horizon)

    # ── 핵심 가격대 ─────────────────────────────────────────────────────
    # support: 가까운 피보 ratio + 지지추세선 + 1ATR 하단 중 최댓값(가장 가까운 지지)
    support_candidates: List[float] = []
    resistance_candidates: List[float] = []

    for k, v in (fib_levels or {}).items():
        try:
            v = float(v)
        except Exception:
            continue
        if v < close_last:
            support_candidates.append(v)
        elif v > close_last:
            resistance_candidates.append(v)

    sup_y_end = (trendlines.get("support") or {}).get("y_end")
    if sup_y_end is not None and float(sup_y_end) < close_last:
        support_candidates.append(float(sup_y_end))
    res_y_end = (trendlines.get("resistance") or {}).get("y_end")
    if res_y_end is not None and float(res_y_end) > close_last:
        resistance_candidates.append(float(res_y_end))

    # 1ATR 하단/상단 최소 보장
    support_candidates.append(close_last - atr)
    resistance_candidates.append(close_last + atr)

    support    = round(max(support_candidates), 2)     # 가장 가까운(가장 큰) 지지
    resistance = round(min(resistance_candidates), 2)  # 가장 가까운(가장 작은) 저항

    # target: 확정 패턴 target_price 우선, 없으면 mid_term mid 또는 가까운 저항/지지
    target = None
    if confirmed:
        tp = confirmed[0].get("target_price")
        if tp:
            target = round(float(tp), 2)
    if target is None:
        target = round(resistance if direction == "bullish" else
                       (support if direction == "bearish" else mid_term["mid"]), 2)

    # stop_loss: 자금관리에서 이미 산출된 2N trailing stop 우선
    stop_loss = position_size.get("trailing_stop")
    if not stop_loss:
        stop_loss = round(close_last - 2 * atr if direction != "bearish" else close_last + 2 * atr, 2)
    else:
        stop_loss = round(float(stop_loss), 2)

    key_levels = {
        "support":    support,
        "resistance": resistance,
        "target":     target,
        "stop_loss":  stop_loss,
        "atr":        round(atr, 2),
    }

    # 종합 메시지
    headline = (
        f"단기({short_horizon}봉) {direction.upper()} 편향 "
        f"({confidence:.0%}) — 예상 가격대 "
        f"{short_term['low']:,.2f} ~ {short_term['high']:,.2f}"
    )

    return {
        "direction":   direction,
        "confidence":  round(confidence, 3),
        "bias_raw":    round(bias_raw, 3),
        "short_term":  short_term,
        "mid_term":    mid_term,
        "key_levels":  key_levels,
        "rationale":   rationale,
        "ml_proba":    ml_proba,
        "headline":    headline,
    }


def analyze(
    ticker:        str,
    df:            pd.DataFrame,
    total_assets:  float = 10_000_000,
    swing_order:   int   = SWING_ORDER,
    num_vol_bins:  int   = VOL_PROFILE_BINS,
) -> AnalysisResult:
    """
    12개 알고리즘을 의존성 순서대로 실행하여 AnalysisResult를 반환한다.

    실행 순서:
      1 detect_swings          → swing_highs, swing_lows
      2 compute_trendlines     → trendlines  (swings 필요)
      3 compute_fibonacci      → fib_levels  (swings 필요)
      4 detect_patterns        → patterns    (swings + trendlines 필요)
      5 compute_volume_profile → profile, poc
      6 compute_ma_grand_cycle → ma_phase, ma_signals
      7 compute_triple_macd    → triple_macd
      8 compute_ichimoku       → ichimoku
      9 compute_stochastic     → stochastic  (swings 필요)
     10 compute_turtle_signals → turtle
     11 compute_position_size  → position
     12 compute_intrinsic_value→ intrinsic
     13 _compute_overall_score → score, signal

    Args:
        ticker:       주식 티커
        df:           OHLCV DataFrame (data_loader.fetch_ohlcv의 반환값)
        total_assets: 총 시드머니 (자금관리 계산용)
        swing_order:  스윙 탐지 민감도 (argrelextrema order)
        num_vol_bins: 매물대 구간 수

    Returns:
        AnalysisResult 데이터클래스
    """
    logger.info("[%s] 분석 시작 (%d봉)", ticker, len(df))

    # 보조지표 컬럼을 df에 직접 추가 (UI 레이어에서 재사용 가능)
    df = df.copy()

    # ── 1. 스윙 고/저점 ──────────────────────────────────────────────────────
    swing_highs, swing_lows = detect_swings(df, order=swing_order)
    logger.debug("[%s] 스윙 고점 %d개, 저점 %d개", ticker, len(swing_highs), len(swing_lows))

    # ── 2. 추세선 ────────────────────────────────────────────────────────────
    trendlines = compute_trendlines(df, swing_highs, swing_lows)

    # ── 3. 피보나치 ──────────────────────────────────────────────────────────
    fib_levels = compute_fibonacci(df, swing_highs, swing_lows)

    # ── 4. 패턴 인식 ─────────────────────────────────────────────────────────
    patterns = detect_patterns(df, swing_highs, swing_lows)

    # ── 5. 매물대 ────────────────────────────────────────────────────────────
    volume_profile, poc_price = compute_volume_profile(df, num_bins=num_vol_bins)

    # ── 6. 이평선 대순환 ──────────────────────────────────────────────────────
    ma_phase, ma_signals = compute_ma_grand_cycle(df)

    # 이평선 컬럼을 df에 추가 (Plotly 시각화 재사용)
    if "ma5_series" in ma_signals:
        df["MA5"]  = ma_signals["ma5_series"]
        df["MA20"] = ma_signals["ma20_series"]
        df["MA40"] = ma_signals["ma40_series"]

    # ── 7. 3중 MACD ───────────────────────────────────────────────────────────
    triple_macd = compute_triple_macd(df)

    # ── 8. 일목균형표 ─────────────────────────────────────────────────────────
    ichimoku = compute_ichimoku(df)

    # ── 9. 스토캐스틱 ────────────────────────────────────────────────────────
    stochastic = compute_stochastic(df, swing_highs, swing_lows)

    # ── 10. 터틀 신호 ─────────────────────────────────────────────────────────
    turtle_signals = compute_turtle_signals(df)

    # ── 11. 자금관리 ──────────────────────────────────────────────────────────
    position_size = compute_position_size(df, total_assets=total_assets)

    # ── 12. 내재가치 ──────────────────────────────────────────────────────────
    current_price = float(df["Close"].iloc[-1])
    intrinsic_value, intrinsic_discount_pct = compute_intrinsic_value(ticker, current_price)

    # ── 13. 종합 점수 & 신호 ──────────────────────────────────────────────────
    overall_score, signal = _compute_overall_score(
        ma_phase=ma_phase,
        triple_macd=triple_macd,
        ichimoku=ichimoku,
        turtle_signals=turtle_signals,
        stochastic=stochastic,
        patterns=patterns,
        intrinsic_discount_pct=intrinsic_discount_pct,
    )

    # ── 13.5. 거래량 신호 ─────────────────────────────────────────────────────
    volume_signals = compute_volume_signals(df)

    # ── 14. 향후 전망 (ML 확률은 UI 단계에서 별도 주입) ───────────────────────
    forecast = compute_forecast(
        df=df,
        ichimoku=ichimoku,
        triple_macd=triple_macd,
        trendlines=trendlines,
        patterns=patterns,
        fib_levels=fib_levels,
        position_size=position_size,
        ma_phase=ma_phase,
        overall_score=overall_score,
        ml_proba=None,
        volume_signals=volume_signals,
    )

    logger.info("[%s] 분석 완료 — 점수: %.1f, 신호: %s, 전망: %s",
                ticker, overall_score, signal, forecast.get("direction"))

    return AnalysisResult(
        ticker=ticker,
        df=df,
        swing_highs=swing_highs,
        swing_lows=swing_lows,
        trendlines=trendlines,
        patterns=patterns,
        fib_levels=fib_levels,
        volume_profile=volume_profile,
        poc_price=poc_price,
        ma_phase=ma_phase,
        ma_signals=ma_signals,
        triple_macd=triple_macd,
        ichimoku=ichimoku,
        stochastic=stochastic,
        turtle_signals=turtle_signals,
        position_size=position_size,
        intrinsic_value=intrinsic_value,
        intrinsic_discount_pct=intrinsic_discount_pct,
        overall_score=overall_score,
        signal=signal,
        forecast=forecast,
        volume_signals=volume_signals,
    )
