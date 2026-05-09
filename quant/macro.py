"""
Macro Engine — Phase 3

목표
-----
FRED(Federal Reserve Economic Data)에서 핵심 거시경제 시계열을 가져와
**Top-Down 매크로 레짐(regime)** 을 자동 판별한다. 헤지펀드 전략 데스크가
매주 검토하는 "글로벌 위험 신호 5종" 을 모두 코드화:

  1. **장단기 금리차 (10y - 2y)** — 음수 = 경기침체 선행 지표
  2. **하이일드 스프레드 (BAML HY OAS)** — 6%↑ = 신용경색 진입
  3. **ISM 제조업 PMI** — 50 미만 = 제조업 수축 (위험자산 비중↓)
  4. **VIX (공포지수)** — 30↑ = 패닉, 12↓ = 과열
  5. **달러지수 (DXY)** — 강달러 = 신흥시장 자금이탈

레짐 분류 (4단계)
-------------------
- **RISK_ON**:  PMI≥52 & 스프레드<4% & 10y-2y>0 & VIX<20  →  공격적 비중
- **NEUTRAL**:  대부분 정상 범위, 1~2개 경계선                →  표준 비중
- **CAUTION**:  PMI<50 OR 스프레드>5% OR 10y-2y<0           →  방어적 비중
- **RISK_OFF**: 위 조건 + VIX>30 OR 스프레드>6%             →  현금/안전자산 위주

사용 예
--------
```python
from quant.macro import fetch_macro_panel, compute_regime, MacroSnapshot

panel = fetch_macro_panel(start="2020-01-01")
snap  = compute_regime(panel)
print(f"Current Regime: {snap.regime} (score={snap.score:.0f}/100)")
print(snap.signals)
```

API 키 필수: FRED_API_KEY (config/settings.py에서 자동 로드)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, Dict, List

import numpy as np
import pandas as pd

try:
    from fredapi import Fred
    _HAS_FRED = True
except ImportError:
    _HAS_FRED = False

from config.settings import FRED_API_KEY, FRED_SERIES

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class MacroSnapshot:
    """현재 시점의 매크로 진단."""
    regime: str                 # 'RISK_ON' | 'NEUTRAL' | 'CAUTION' | 'RISK_OFF'
    score: float                # 0~100 (높을수록 RISK_ON)
    signals: Dict[str, str]     # 각 지표별 진단 문구
    indicators: Dict[str, float]  # 현재 값 스냅샷
    panel: pd.DataFrame         # 정렬된 전체 시계열
    asof: pd.Timestamp = None
    summary: str = ""


# ════════════════════════════════════════════════════════════════════════════
# FRED 데이터 페칭
# ════════════════════════════════════════════════════════════════════════════
def _get_fred_client() -> Optional["Fred"]:
    """FRED 클라이언트 인스턴스 (API 키 / 라이브러리 부재 시 None)."""
    if not _HAS_FRED:
        logger.warning("fredapi not installed. pip install fredapi")
        return None
    # 모듈 캐시 우회: 매 호출 시 st.secrets / 환경변수에서 키를 재조회
    import os
    key = ""
    try:
        import streamlit as st
        key = st.secrets.get("FRED_API_KEY", "") or ""
    except Exception:
        pass
    if not key:
        key = os.environ.get("FRED_API_KEY", FRED_API_KEY)
    if not key:
        logger.warning("FRED_API_KEY missing in secrets/env. Macro module disabled.")
        return None
    return Fred(api_key=key)


def fetch_fred_series(
    series_id: str,
    start: Optional[str] = None,
    end: Optional[str]   = None,
) -> pd.Series:
    """단일 시리즈 페치. 실패 시 빈 Series."""
    fred = _get_fred_client()
    if fred is None:
        return pd.Series(dtype=float, name=series_id)
    try:
        s = fred.get_series(
            series_id,
            observation_start=start,
            observation_end=end,
        )
        s.name = series_id
        s.index = pd.to_datetime(s.index)
        return s.sort_index()
    except Exception as exc:
        logger.error("FRED fetch failed for %s: %s", series_id, exc)
        return pd.Series(dtype=float, name=series_id)


def fetch_macro_panel(
    series_map: Dict[str, str] = None,
    start: Optional[str] = None,
    end:   Optional[str] = None,
) -> pd.DataFrame:
    """
    config의 FRED_SERIES 전체를 한 번에 가져와서 일별 패널로 정렬.

    Args:
        series_map: {key: fred_series_id}. None이면 config.FRED_SERIES 사용.
        start, end: 'YYYY-MM-DD'. start 기본 5년 전.

    Returns:
        DataFrame — columns=key, DatetimeIndex (영업일), ffill 적용.
        FRED 키 없거나 페치 실패 시 빈 DataFrame.
    """
    if series_map is None:
        series_map = FRED_SERIES

    if start is None:
        start = (datetime.today() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    fred = _get_fred_client()
    if fred is None:
        return pd.DataFrame()

    series_dict: Dict[str, pd.Series] = {}
    for key, sid in series_map.items():
        s = fetch_fred_series(sid, start=start, end=end)
        if not s.empty:
            series_dict[key] = s
        else:
            logger.warning("Skipping %s (%s) — empty response", key, sid)

    if not series_dict:
        return pd.DataFrame()

    panel = pd.DataFrame(series_dict)
    # 일별 영업일 인덱스 표준화
    bday_idx = pd.bdate_range(panel.index.min(), panel.index.max())
    panel = panel.reindex(bday_idx).ffill()
    panel.index.name = "Date"

    # CPI 같은 월간 지표는 전년대비(YoY) 변환이 더 유용
    if "us_cpi_yoy" in panel.columns:
        panel["us_cpi_yoy"] = panel["us_cpi_yoy"].pct_change(252) * 100  # YoY %

    if "us_m2" in panel.columns:
        panel["us_m2_yoy"] = panel["us_m2"].pct_change(252) * 100

    # 장단기 스프레드 자동 계산
    if "us_10y_yield" in panel.columns and "us_2y_yield" in panel.columns:
        panel["yield_curve_2_10"] = panel["us_10y_yield"] - panel["us_2y_yield"]

    return panel


# ════════════════════════════════════════════════════════════════════════════
# 레짐 분류 — 5개 시그널 → 종합 점수
# ════════════════════════════════════════════════════════════════════════════
def _signal_yield_curve(latest: float) -> tuple:
    """장단기 금리차 (10y-2y). 음수면 경기침체 경고."""
    if pd.isna(latest):
        return 50.0, "DATA_NA"
    if latest < -0.5:
        return 0.0,  f"DEEP_INVERSION ({latest:+.2f}%) — 경기침체 강력 경고"
    if latest < 0.0:
        return 25.0, f"INVERTED ({latest:+.2f}%) — 침체 선행 신호 발현"
    if latest < 0.5:
        return 50.0, f"FLAT ({latest:+.2f}%) — 정상화 단계, 주의 관찰"
    if latest < 1.5:
        return 75.0, f"NORMAL ({latest:+.2f}%) — 건전한 수익률 곡선"
    return 90.0, f"STEEP ({latest:+.2f}%) — 강한 경기 확장 기대"


def _signal_hy_spread(latest: float) -> tuple:
    """HY OAS 스프레드 (BAMLH0A0HYM2, %). 6%↑ 신용경색."""
    if pd.isna(latest):
        return 50.0, "DATA_NA"
    if latest > 8.0:
        return 0.0,  f"CRISIS ({latest:.2f}%) — 신용시장 위기 진행 중"
    if latest > 6.0:
        return 15.0, f"STRESS ({latest:.2f}%) — 신용경색, 위험자산 회피"
    if latest > 5.0:
        return 35.0, f"ELEVATED ({latest:.2f}%) — 스프레드 확대 경계"
    if latest > 4.0:
        return 60.0, f"NORMAL ({latest:.2f}%) — 평균 수준"
    if latest > 3.0:
        return 80.0, f"TIGHT ({latest:.2f}%) — 위험선호 심리"
    return 90.0, f"VERY_TIGHT ({latest:.2f}%) — 과도한 낙관 (꼭지 경계)"


def _signal_ism_pmi(latest: float) -> tuple:
    """ISM 제조업 PMI. 50 = 확장/수축 분기점."""
    if pd.isna(latest):
        return 50.0, "DATA_NA"
    if latest > 55:
        return 90.0, f"STRONG_EXPANSION ({latest:.1f}) — 제조업 강한 확장"
    if latest > 52:
        return 75.0, f"EXPANSION ({latest:.1f}) — 안정적 확장"
    if latest > 50:
        return 60.0, f"MILD_EXPANSION ({latest:.1f}) — 약한 확장"
    if latest > 47:
        return 35.0, f"CONTRACTION ({latest:.1f}) — 제조업 수축"
    return 10.0, f"DEEP_CONTRACTION ({latest:.1f}) — 심각한 수축"


def _signal_vix(latest: float) -> tuple:
    """VIX. 30↑ 패닉, 12↓ 과열."""
    if pd.isna(latest):
        return 50.0, "DATA_NA"
    if latest > 35:
        return 5.0,  f"PANIC ({latest:.1f}) — 시장 패닉, 단기 바닥 가능"
    if latest > 25:
        return 25.0, f"FEAR ({latest:.1f}) — 위험회피 심리 강화"
    if latest > 18:
        return 55.0, f"NORMAL ({latest:.1f}) — 평균적 변동성"
    if latest > 14:
        return 75.0, f"COMPLACENT ({latest:.1f}) — 안정적 추세장"
    return 85.0, f"EUPHORIC ({latest:.1f}) — 과도한 안일함, 변동성 폭발 경계"


def _signal_dxy(panel: pd.DataFrame) -> tuple:
    """달러지수 추세 — 6개월 변화율."""
    if "dxy" not in panel.columns:
        return 50.0, "DATA_NA"
    s = panel["dxy"].dropna()
    if len(s) < 130:
        return 50.0, "INSUFFICIENT_HISTORY"
    chg = s.iloc[-1] / s.iloc[-126] - 1.0
    if chg > 0.07:
        return 30.0, f"STRONG_USD ({chg:+.1%} 6M) — 신흥국 자금이탈 압력"
    if chg > 0.03:
        return 45.0, f"FIRMING_USD ({chg:+.1%} 6M) — 달러 점진 강세"
    if chg > -0.03:
        return 60.0, f"STABLE_USD ({chg:+.1%} 6M) — 안정 구간"
    if chg > -0.07:
        return 70.0, f"SOFTENING_USD ({chg:+.1%} 6M) — 약달러, 신흥시장 우호"
    return 80.0, f"WEAK_USD ({chg:+.1%} 6M) — 글로벌 유동성 확대 신호"


def _signal_inflation(panel: pd.DataFrame) -> tuple:
    """CPI YoY — 인플레이션 사이클."""
    if "us_cpi_yoy" not in panel.columns:
        return 50.0, "DATA_NA"
    latest = panel["us_cpi_yoy"].dropna().iloc[-1] if not panel["us_cpi_yoy"].dropna().empty else float("nan")
    if pd.isna(latest):
        return 50.0, "DATA_NA"
    if latest > 6:
        return 15.0, f"HIGH_INFLATION ({latest:.1f}%) — 긴축 강화 위험"
    if latest > 4:
        return 35.0, f"ELEVATED ({latest:.1f}%) — 정책 부담 지속"
    if latest > 2.5:
        return 65.0, f"NEAR_TARGET ({latest:.1f}%) — 정상 범위"
    if latest > 1.5:
        return 75.0, f"BENIGN ({latest:.1f}%) — 우호적 환경"
    if latest < 0:
        return 25.0, f"DEFLATION ({latest:.1f}%) — 디플레이션 위험"
    return 70.0, f"LOW_INFLATION ({latest:.1f}%) — 완화 여력"


# ════════════════════════════════════════════════════════════════════════════
# 종합 진단
# ════════════════════════════════════════════════════════════════════════════
def compute_regime(panel: pd.DataFrame) -> MacroSnapshot:
    """
    매크로 패널 → 현재 레짐 + 0~100 종합 점수.

    가중치 (총합 100):
      - 신용 스프레드 (HY)         25
      - 장단기 금리차              20
      - ISM 제조업                 20
      - VIX                        15
      - 달러지수 6M 변화율          10
      - CPI YoY                    10
    """
    if panel is None or panel.empty:
        return MacroSnapshot(
            regime="UNKNOWN",
            score=float("nan"),
            signals={},
            indicators={},
            panel=pd.DataFrame(),
            summary="No macro data available — check FRED_API_KEY",
        )

    last = panel.iloc[-1]
    indicators = {k: float(last[k]) if k in last.index and not pd.isna(last[k]) else float("nan")
                  for k in panel.columns}

    # 각 시그널 점수 + 진단 문구
    score_yc, sig_yc = _signal_yield_curve(indicators.get("yield_curve_2_10", float("nan")))
    score_hy, sig_hy = _signal_hy_spread(indicators.get("hy_spread", float("nan")))
    score_pmi,sig_pmi = _signal_ism_pmi(indicators.get("ism_manufacturing", float("nan")))
    score_vix,sig_vix = _signal_vix(indicators.get("vix", float("nan")))
    score_dxy,sig_dxy = _signal_dxy(panel)
    score_cpi,sig_cpi = _signal_inflation(panel)

    weights = {
        "hy_spread":         0.25,
        "yield_curve":       0.20,
        "ism_manufacturing": 0.20,
        "vix":               0.15,
        "dxy_6m":            0.10,
        "cpi_yoy":           0.10,
    }
    score_components = {
        "hy_spread":         score_hy,
        "yield_curve":       score_yc,
        "ism_manufacturing": score_pmi,
        "vix":               score_vix,
        "dxy_6m":            score_dxy,
        "cpi_yoy":           score_cpi,
    }
    total_score = sum(weights[k] * score_components[k] for k in weights)

    # 레짐 분류
    if total_score >= 70:
        regime = "RISK_ON"
    elif total_score >= 50:
        regime = "NEUTRAL"
    elif total_score >= 30:
        regime = "CAUTION"
    else:
        regime = "RISK_OFF"

    signals = {
        "yield_curve":       sig_yc,
        "hy_spread":         sig_hy,
        "ism_manufacturing": sig_pmi,
        "vix":               sig_vix,
        "dxy_6m":            sig_dxy,
        "cpi_yoy":           sig_cpi,
    }

    summary = (
        f"[{regime}] score={total_score:.1f} | "
        f"HY={indicators.get('hy_spread','?'):.2f}% "
        f"10-2={indicators.get('yield_curve_2_10','?'):.2f}% "
        f"PMI={indicators.get('ism_manufacturing','?'):.1f} "
        f"VIX={indicators.get('vix','?'):.1f}"
    )

    return MacroSnapshot(
        regime=regime,
        score=float(total_score),
        signals=signals,
        indicators=indicators,
        panel=panel,
        asof=panel.index[-1],
        summary=summary,
    )


# ════════════════════════════════════════════════════════════════════════════
# 자산배분 가이드 (레짐 → 비중 추천)
# ════════════════════════════════════════════════════════════════════════════
ALLOCATION_BY_REGIME: Dict[str, Dict[str, float]] = {
    "RISK_ON":  {"equity": 0.80, "bond": 0.10, "cash": 0.05, "gold": 0.05},
    "NEUTRAL":  {"equity": 0.60, "bond": 0.25, "cash": 0.10, "gold": 0.05},
    "CAUTION":  {"equity": 0.40, "bond": 0.35, "cash": 0.15, "gold": 0.10},
    "RISK_OFF": {"equity": 0.20, "bond": 0.40, "cash": 0.30, "gold": 0.10},
    "UNKNOWN":  {"equity": 0.50, "bond": 0.30, "cash": 0.15, "gold": 0.05},
}


def recommend_allocation(snapshot: MacroSnapshot) -> Dict[str, float]:
    """레짐 기반 자산군 비중 추천."""
    return ALLOCATION_BY_REGIME.get(snapshot.regime, ALLOCATION_BY_REGIME["UNKNOWN"]).copy()


# ════════════════════════════════════════════════════════════════════════════
# 백테스트용 거시 피처 (ML/포트폴리오 입력)
# ════════════════════════════════════════════════════════════════════════════
def build_macro_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    ML 학습용 거시 피처 생성.

    원본 시계열을 다음 변환을 거쳐 안정적인 stationary 피처로 변환:
      - 절대값(yield, spread, vix, pmi)
      - 변화율(M2, dxy, cpi)
      - 5일/20일 이격
    """
    if panel is None or panel.empty:
        return pd.DataFrame()

    feats = pd.DataFrame(index=panel.index)

    # 그대로 사용할 절대값
    for col in ["us_10y_yield", "us_2y_yield", "yield_curve_2_10",
                "hy_spread", "ism_manufacturing", "vix", "us_cpi_yoy"]:
        if col in panel.columns:
            feats[col] = panel[col]

    # 변화율 (모멘텀)
    if "dxy" in panel.columns:
        feats["dxy_chg5"]  = panel["dxy"].pct_change(5)
        feats["dxy_chg20"] = panel["dxy"].pct_change(20)
    if "us_m2" in panel.columns:
        feats["m2_chg20"] = panel["us_m2"].pct_change(20)
    if "vix" in panel.columns:
        feats["vix_chg5"] = panel["vix"].pct_change(5)
    if "hy_spread" in panel.columns:
        feats["hy_chg5"]  = panel["hy_spread"].diff(5)
    if "us_10y_yield" in panel.columns:
        feats["10y_chg5"] = panel["us_10y_yield"].diff(5)

    return feats.ffill()
