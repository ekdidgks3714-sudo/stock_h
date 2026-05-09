"""
Ultimate Quant Dashboard — Streamlit UI Layer (Phase 5)

이 모듈은 분석/ML/포트폴리오/백테스트/매크로 모든 Phase 결과를
8개 탭으로 통합한 메인 UI 진입점이다.

진입점:
    pages/01_Quant_Dashboard.py 가 `from quant_app import main; main()` 로 호출.

탭 구성 (8탭 — 스캐너는 '포트폴리오 최적화' 탭에 통합):
    1. 📈 차트 분석           — 캔들+MA+일목+추세선+피보나치+스토캐스틱+패턴
    2. 🐢 터틀 신호           — 20일/55일 돌파 + S파동
    3. 💰 자금관리             — ATR 포지션사이징 (내 포트폴리오 연동)
    4. 🤖 ML 예측             — XGBoost+LightGBM 5:5 앙상블
    5. 💼 내 포트폴리오        — 보유 + 일괄 분석 (정수 수량)
    6. 📦 포트폴리오 최적화 v2 — 리스크 프로필 + 테마 스캐너 통합 + 리밸런스 플랜
    7. 🔄 백테스트             — 단일종목 전략 + 추천 포트폴리오 백테스트
    8. 🌍 매크로               — FRED 레짐 + 자산배분 추천
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Streamlit 환경에서만 실제 import (단위테스트 시 stub 가능)
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 프로젝트 모듈
from quant.data_loader import fetch_ohlcv, fetch_daily_returns
from quant.analyzer    import (
    analyze, AnalysisResult, compute_forecast,
    VOL_HEALTHY_UP, VOL_SUSPICIOUS_UP, VOL_HEAVY_SELL, VOL_LIGHT_DOWN, VOL_NEUTRAL,
)
from quant.ml_engine   import train_predictor, predict_next, MLModel
from quant.portfolio   import (
    optimize_portfolio, FrontierResult, discrete_allocation,
    optimize_for_profile, select_primary_portfolio,
)
from quant.backtest    import (
    run_buy_hold, run_turtle_backtest, run_ma_crossover_backtest,
    run_atr_breakout_backtest, run_signal_strength_backtest,
    run_recommended_fixed, run_recommended_walkforward,
    compare_strategies, BacktestResult,
)
from quant.macro       import (
    fetch_macro_panel, compute_regime, recommend_allocation,
    build_macro_features, MacroSnapshot,
)
from quant.scanner import (
    scan_value_trend_volume, scan_momentum_breakout, scan_deep_value,
    get_kospi_universe, get_kosdaq_universe, ScanResult,
)
from config.settings import (
    DEFAULT_KR_UNIVERSE, DEFAULT_US_UNIVERSE,
    SCANNER_MIN_SCORE, BACKTEST_INITIAL_CASH, BACKTEST_COMMISSION,
    BACKTEST_SLIPPAGE, RISK_FREE_RATE, TARGET_VOLATILITY,
    PREDICTION_HORIZON_DAYS, FRED_API_KEY, PROFILE_CONFIG,
)

# 한글 종목명 검색 + 사용자 포트폴리오 영속화 + 일괄 분석
from dataclasses import asdict
from quant.ticker_resolver import (
    resolve_ticker, looks_like_ticker, lookup_name, AmbiguousTickerError,
    try_resolve, get_load_status,
)
from quant.portfolio_state import (
    Holding, PortfolioState, load_portfolio, save_portfolio,
)
from quant.batch import batch_analyze, compute_current_weights


# ════════════════════════════════════════════════════════════════════════════
# 공통 스타일
# ════════════════════════════════════════════════════════════════════════════
DARK_BG = "#1A1A2E"
GRID_C  = "#333"


@st.cache_data(ttl=300)
def _get_fx_rate() -> float:
    """실시간 USD/KRW 환율을 yfinance로 조회 (5분 캐시). 실패 시 1300 반환."""
    try:
        import yfinance as yf
        df = yf.download("KRW=X", period="5d", progress=False, auto_adjust=True)
        if df is not None and not df.empty:
            return float(df["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return 1300.0


def _hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    """#RRGGBB → rgba(r,g,b,alpha) 변환 (Plotly fillcolor용)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def fmt_price(v: float, is_kr: bool) -> str:
    """원화: ₩정수(콤마), 달러: $소수점2자리(콤마)"""
    if is_kr:
        return f"₩{int(round(v)):,}"
    return f"${v:,.2f}"


def _apply_dark_layout(fig: go.Figure, height: int = 600, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color="white"),
        legend=dict(font=dict(color="white"), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=20, t=40, b=20),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID_C, zerolinecolor=GRID_C, tickfont=dict(color="white"))
    fig.update_yaxes(gridcolor=GRID_C, zerolinecolor=GRID_C, tickfont=dict(color="white"))
    return fig


SIGNAL_ICONS = {
    "STRONG_BUY":  "🟢",
    "BUY":         "🟩",
    "HOLD":        "🟡",
    "SELL":        "🟥",
    "STRONG_SELL": "🔴",
}


def _ma_phase_name(phase: int) -> str:
    return {
        1: "역배열·바닥",  2: "정배열·초기",  3: "정배열·안정",
        4: "정배열·과열",  5: "정배열·와해",  6: "역배열·반등초기",
    }.get(phase, "UNKNOWN")


def _compute_total_assets(ticker: str) -> float:
    """
    '내 포트폴리오' 탭의 현금 + 평가금액(평균단가 기준)을 합산해 자금관리/포지션
    사이징의 기준 금액으로 사용. 포트폴리오가 비어 있으면 통화별 fallback.

    KR 티커(.KS/.KQ)는 KRW, 그 외는 USD 기준으로 통화 매칭.
    """
    state = st.session_state.get("my_portfolio")
    if state is None:
        try:
            state = load_portfolio()
        except Exception:
            state = PortfolioState()
    is_kr = ticker.endswith(".KS") or ticker.endswith(".KQ")
    if is_kr:
        cash = float(state.cash_krw)
        held = sum(float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "KRW")
    else:
        cash = float(state.cash_usd)
        held = sum(float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "USD")
    total = cash + held
    if total <= 0:
        return 10_000_000.0 if is_kr else 10_000.0
    return float(total)


# ════════════════════════════════════════════════════════════════════════════
# Tab 1 — 차트 분석
# ════════════════════════════════════════════════════════════════════════════

# 거래량 분류 → 색상 (진한 색=확신 신호, 옅은 색=속임수/가벼운 신호)
_VOL_COLOR = {
    VOL_HEALTHY_UP:    "#26A69A",  # 진한 녹색: 거래량 동반 상승 (진성)
    VOL_SUSPICIOUS_UP: "#80CBC4",  # 옅은 녹색: 거래량 없는 상승 (속임수 의심)
    VOL_HEAVY_SELL:    "#EF5350",  # 진한 빨강: 거래량 동반 하락
    VOL_LIGHT_DOWN:    "#FFCDD2",  # 옅은 빨강: 거래량 없는 하락 (가벼운 조정)
    VOL_NEUTRAL:       "#9E9E9E",  # 회색: 변화 미미
}

_VOL_LABEL = {
    VOL_HEALTHY_UP:    "거래량 동반 상승",
    VOL_SUSPICIOUS_UP: "거래량 없는 상승 (속임수 의심)",
    VOL_HEAVY_SELL:    "거래량 동반 하락",
    VOL_LIGHT_DOWN:    "거래량 없는 하락 (가벼운 조정)",
    VOL_NEUTRAL:       "변화 미미",
}


def _render_volume_panel(volume_signals: Dict) -> None:
    """거래량 신호 종합 패널 — 최근 봉 분류, OBV 다이버전스, 속임수 경고."""
    st.markdown("### 📊 거래량 분석 (Volume Confirmation)")

    latest    = volume_signals.get("latest") or {}
    summary   = volume_signals.get("recent_summary") or {}
    obv_div   = volume_signals.get("obv_divergence", "none")
    deceit    = volume_signals.get("deceit_score", 0.0)
    warns     = volume_signals.get("warnings") or []

    last_class = latest.get("bar_class", "")
    last_label = _VOL_LABEL.get(last_class, last_class)
    last_color = _VOL_COLOR.get(last_class, "#888888")

    # 최근 봉 카드
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("최근봉 분류", last_label)
    c2.metric("당일 등락률",  f"{latest.get('pct_chg', 0):+.2f}%")
    c3.metric("거래량 / 평균", f"{latest.get('vol_ratio', 0):.2f}×")
    deceit_arrow = "🟢 진성 우세" if deceit > 0.15 else ("🔴 속임수 우세" if deceit < -0.15 else "🟡 중립")
    c4.metric("진성/속임수 점수", f"{deceit_arrow} ({deceit:+.2f})")

    # 색상 표시
    st.markdown(
        f"<div style='border-left:5px solid {last_color};padding:6px 10px;"
        f"background:rgba(255,255,255,0.04);border-radius:4px'>"
        f"<b>오늘({latest.get('date','-')})</b> — {last_label} "
        f"(거래량 {latest.get('vol_ratio',0):.2f}× 평균)</div>",
        unsafe_allow_html=True,
    )

    # 최근 5봉 분류 분포
    st.markdown("##### 최근 5봉 분류 분포")
    cols = st.columns(5)
    for col, key in zip(cols, [VOL_HEALTHY_UP, VOL_SUSPICIOUS_UP, VOL_HEAVY_SELL, VOL_LIGHT_DOWN, VOL_NEUTRAL]):
        col.metric(_VOL_LABEL[key].split(" (")[0], f"{summary.get(key, 0)} 봉")

    # OBV 다이버전스
    div_msg = {
        "bullish_divergence": "✅ 강세 다이버전스 — 가격은 신저가지만 OBV는 상승. 하락 마무리/반등 가능 신호.",
        "bearish_divergence": "⚠️ 약세 다이버전스 — 가격은 신고가지만 OBV는 미달. 상승 속임수 가능성.",
        "none":               "OBV-가격 다이버전스 없음.",
    }.get(obv_div, "OBV-가격 다이버전스 없음.")
    if obv_div == "bearish_divergence":
        st.error(div_msg)
    elif obv_div == "bullish_divergence":
        st.success(div_msg)
    else:
        st.caption(div_msg)

    # 경고/메시지
    if warns:
        st.markdown("##### 🚨 신호 메시지")
        for w in warns:
            st.write(f"- {w}")

    with st.expander("📖 거래량 분류 기준"):
        st.markdown("""
        - **거래량 동반 상승** (HEALTHY_UP): 가격↑ + 거래량 ≥ 20일 평균 → 진성 상승
        - **거래량 없는 상승** (SUSPICIOUS_UP): 가격↑ + 거래량 < 평균 → 추세 약화·속임수 의심
        - **거래량 동반 하락** (HEAVY_SELL): 가격↓ + 거래량 ≥ 평균 → 매도세 강함
        - **거래량 없는 하락** (LIGHT_DOWN): 가격↓ + 거래량 < 평균 → 일시 조정·반등 여지
        - **OBV(On-Balance Volume)**: 종가가 오르면 +Vol, 내리면 -Vol 누적. 가격과 다이버전스 발생 시 추세 반전 시그널.
        - **Climax Volume**: 평균 대비 2.5배 이상 + 큰 봉 → 단기 정점/저점 가능
        - **Volume Dry-up**: 거래량 평균의 40% 이하 + 좁은 박스 → 방향성 돌파 임박
        - **20일 고가 돌파 + 거래량 1.5배** → 진성돌파 / 거래량 미달 → 가짜돌파 의심
        """)


def _overlay_forecast(fig: go.Figure, df: pd.DataFrame, forecast: Dict, is_kr: bool = False) -> None:
    """캔들 차트(row=1)에 미래 가격 영역(콘)과 핵심 가격대 라인을 추가."""
    short_term = forecast.get("short_term") or {}
    mid_term   = forecast.get("mid_term") or {}
    key_levels = forecast.get("key_levels") or {}
    if not short_term or not mid_term:
        return

    last_date = df.index[-1]
    # 영업일 가정으로 미래 일자 생성
    short_days = int(short_term.get("days", 5))
    mid_days   = int(mid_term.get("days", 20))
    future_dates_short = pd.bdate_range(last_date, periods=short_days + 1)[1:]
    future_dates_mid   = pd.bdate_range(last_date, periods=mid_days + 1)[1:]

    close_last = float(df["Close"].iloc[-1])

    # 콘 보간: close_last → mid_term mid (선형) / 양 끝 low~high
    def _cone(dates, end_low, end_mid, end_high, start=close_last):
        n = len(dates)
        # 시작은 한 점, 끝은 분포 — 점진적으로 벌어지는 콘
        mids  = np.linspace(start, end_mid,  n)
        lows  = np.linspace(start, end_low,  n)
        highs = np.linspace(start, end_high, n)
        return mids, lows, highs

    # 중기 콘 (옅게)
    mids_m, lows_m, highs_m = _cone(future_dates_mid,
                                    mid_term["low"], mid_term["mid"], mid_term["high"])
    fig.add_trace(go.Scatter(
        x=list(future_dates_mid) + list(future_dates_mid[::-1]),
        y=list(highs_m) + list(lows_m[::-1]),
        fill="toself", fillcolor="rgba(255,215,0,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"중기 예상범위 ({mid_days}봉)",
        hoverinfo="skip",
        showlegend=True,
    ), row=1, col=1)

    # 단기 콘 (진하게)
    mids_s, lows_s, highs_s = _cone(future_dates_short,
                                    short_term["low"], short_term["mid"], short_term["high"])
    fig.add_trace(go.Scatter(
        x=list(future_dates_short) + list(future_dates_short[::-1]),
        y=list(highs_s) + list(lows_s[::-1]),
        fill="toself", fillcolor="rgba(0,191,255,0.18)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"단기 예상범위 ({short_days}봉)",
        hoverinfo="skip",
        showlegend=True,
    ), row=1, col=1)

    # 중심 추정선
    fig.add_trace(go.Scatter(
        x=future_dates_mid, y=mids_m,
        mode="lines",
        line=dict(color="#FFD700", width=1.5, dash="dot"),
        name="예상 중심선",
    ), row=1, col=1)

    # 핵심 가격대 수평선
    level_palette = [
        ("target",     "🎯 목표가",  "#26A69A"),
        ("resistance", "저항",      "#FF6B6B"),
        ("support",    "지지",      "#4ECDC4"),
        ("stop_loss",  "🛑 손절",   "#EF5350"),
    ]
    for key, label, color in level_palette:
        v = key_levels.get(key)
        if v is None:
            continue
        fig.add_hline(
            y=float(v),
            line=dict(color=color, width=1.0, dash="dashdot"),
            annotation_text=f"{label} {fmt_price(float(v), is_kr)}",
            annotation_position="left",
            row=1, col=1,
        )


def _render_forecast_panel(forecast: Dict, is_kr: bool = False) -> None:
    """차트 아래 향후 전망 종합 패널."""
    st.markdown("### 🔮 향후 전망 (Forecast)")

    direction  = forecast.get("direction", "neutral")
    confidence = forecast.get("confidence", 0.0)
    headline   = forecast.get("headline", "")
    short_t    = forecast.get("short_term") or {}
    mid_t      = forecast.get("mid_term") or {}
    levels     = forecast.get("key_levels") or {}
    rationale  = forecast.get("rationale") or []
    ml_proba   = forecast.get("ml_proba")

    dir_icon = {"bullish": "🟢 상승 우세", "bearish": "🔴 하락 우세",
                "neutral": "🟡 중립/관망"}.get(direction, "⚪")

    # 헤드라인 박스
    if direction == "bullish":
        st.success(f"**{dir_icon}** ({confidence:.0%}) — {headline}")
    elif direction == "bearish":
        st.error(f"**{dir_icon}** ({confidence:.0%}) — {headline}")
    else:
        st.warning(f"**{dir_icon}** ({confidence:.0%}) — {headline}")

    # 시나리오 카드
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### ⏱️ 단기 시나리오")
        st.metric(f"{short_t.get('days','-')}봉 후 중심값", fmt_price(short_t.get('mid', 0), is_kr))
        st.caption(f"예상 범위: {fmt_price(short_t.get('low',0), is_kr)} ~ {fmt_price(short_t.get('high',0), is_kr)}")
    with c2:
        st.markdown("##### 📅 중기 시나리오")
        st.metric(f"{mid_t.get('days','-')}봉 후 중심값", fmt_price(mid_t.get('mid', 0), is_kr))
        st.caption(f"예상 범위: {fmt_price(mid_t.get('low',0), is_kr)} ~ {fmt_price(mid_t.get('high',0), is_kr)}")

    # 핵심 가격대
    st.markdown("##### 🧭 핵심 가격대")
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("🎯 목표가", fmt_price(levels.get('target', 0), is_kr))
    l2.metric("저항선",   fmt_price(levels.get('resistance', 0), is_kr))
    l3.metric("지지선",   fmt_price(levels.get('support', 0), is_kr))
    l4.metric("🛑 손절가", fmt_price(levels.get('stop_loss', 0), is_kr))
    st.caption(f"ATR(20): {fmt_price(levels.get('atr', 0), is_kr)}")

    # 근거
    with st.expander("📖 판단 근거"):
        if ml_proba is not None:
            st.info(f"ML(XGB+LGBM 5일후 상승확률) **{ml_proba:.1%}** 가 가중에 포함됨")
        else:
            st.caption("ℹ️ ML 탭에서 모델을 학습하면 ML 확률이 자동 가중됩니다.")
        for r in rationale:
            st.write(f"- {r}")


def render_chart_tab(result: AnalysisResult) -> None:
    df = result.df
    _ticker = getattr(result, "ticker", "") or st.session_state.get("quant_ticker", "")
    _is_kr  = _ticker.endswith(".KS") or _ticker.endswith(".KQ")

    # ── 현재가 요약 ───────────────────────────────────────────────────────
    if len(df) >= 2:
        cur_price  = float(df["Close"].iloc[-1])
        prev_price = float(df["Close"].iloc[-2])
        chg        = cur_price - prev_price
        chg_pct    = chg / prev_price * 100
        high52 = float(df["High"].rolling(min(252, len(df))).max().iloc[-1])
        low52  = float(df["Low"].rolling(min(252, len(df))).min().iloc[-1])
        _chg_str = (f"₩{int(round(abs(chg))):,}" if _is_kr else f"${abs(chg):,.2f}")
        _chg_str = (f"+{_chg_str}" if chg >= 0 else f"-{_chg_str}") + f" ({chg_pct:+.2f}%)"
        _c1, _c2, _c3, _c4 = st.columns(4)
        _c1.metric("현재가", fmt_price(cur_price, _is_kr), _chg_str)
        _c2.metric("전일 종가", fmt_price(prev_price, _is_kr))
        _c3.metric("52주 고가", fmt_price(high52, _is_kr))
        _c4.metric("52주 저가", fmt_price(low52, _is_kr))

    # ── ML 확률이 있으면 forecast를 ML 포함으로 재계산 ─────────────────────
    forecast       = result.forecast or {}
    volume_signals = result.volume_signals or {}
    ml_model = st.session_state.get("ml_model")
    if ml_model is not None:
        try:
            macro_feats_cached = st.session_state.get("ml_macro_feats")
            ml_proba, _ = predict_next(ml_model, df, macro=macro_feats_cached)
            forecast = compute_forecast(
                df=df,
                ichimoku=result.ichimoku,
                triple_macd=result.triple_macd,
                trendlines=result.trendlines,
                patterns=result.patterns,
                fib_levels=result.fib_levels,
                position_size=result.position_size,
                ma_phase=result.ma_phase,
                overall_score=result.overall_score,
                ml_proba=float(ml_proba),
                volume_signals=volume_signals,
            )
        except Exception:
            pass  # ML 재계산 실패 시 기본 forecast 사용

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        row_heights=[0.46, 0.18, 0.18, 0.18],
        subplot_titles=[
            "가격 + MA + 일목구름 + 추세선 + 피보나치 + 향후전망",
            "거래량 (분류 색상) + OBV",
            "스토캐스틱",
            "MACD (5-20)",
        ],
        vertical_spacing=0.04,
        specs=[[{}], [{"secondary_y": True}], [{}], [{}]],
    )

    # ── 캔들 ─────────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="OHLCV",
        increasing_line_color="#26A69A",
        decreasing_line_color="#EF5350",
    ), row=1, col=1)

    # ── 현재가 수평선 ────────────────────────────────────────────────────
    _last_close = float(df["Close"].iloc[-1])
    fig.add_hline(
        y=_last_close,
        line=dict(color="#FFD700", width=1.5, dash="dot"),
        annotation_text=f"현재가 {fmt_price(_last_close, _is_kr)}",
        annotation_position="top right",
        annotation_font_color="#FFD700",
        row=1, col=1,
    )

    # ── 이평선 ───────────────────────────────────────────────────────────
    for ma_col, color in [("MA5", "#FFD700"), ("MA20", "#00BFFF"), ("MA40", "#FF69B4")]:
        if ma_col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[ma_col],
                name=ma_col, line=dict(color=color, width=1.2),
            ), row=1, col=1)

    # ── 일목 구름 ────────────────────────────────────────────────────────
    ichi = result.ichimoku
    sa = ichi.get("senkou_a")
    sb = ichi.get("senkou_b")
    if isinstance(sa, pd.Series) and not sa.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=sa.values[:len(df)],
            name="Senkou A", line=dict(color="rgba(0,200,100,0.5)", width=1),
        ), row=1, col=1)
    if isinstance(sb, pd.Series) and not sb.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=sb.values[:len(df)],
            name="Senkou B", line=dict(color="rgba(200,50,50,0.5)", width=1),
            fill="tonexty", fillcolor="rgba(100,200,100,0.08)",
        ), row=1, col=1)

    # ── 추세선 ───────────────────────────────────────────────────────────
    for line_key, color in [("resistance", "#FF6B6B"), ("support", "#4ECDC4")]:
        tl = result.trendlines.get(line_key, {})
        if tl.get("slope") is not None and tl.get("x_start") is not None:
            x_s, x_e = int(tl["x_start"]), int(tl["x_end"])
            if 0 <= x_s < len(df) and 0 <= x_e < len(df):
                fig.add_trace(go.Scatter(
                    x=[df.index[x_s], df.index[x_e]],
                    y=[tl["y_start"], tl["y_end"]],
                    mode="lines",
                    name=f"{line_key.capitalize()} TL (R²={tl['r2']:.2f})",
                    line=dict(color=color, width=1.5, dash="dash"),
                ), row=1, col=1)

    # ── 피보나치 ─────────────────────────────────────────────────────────
    fib = result.fib_levels or {}
    fib_palette = {"0.236": "#FFD700", "0.382": "#FFA500", "0.5": "#FF8C00",
                   "0.618": "#FF6347", "0.786": "#DC143C"}
    for ratio, color in fib_palette.items():
        if ratio in fib:
            fig.add_hline(
                y=fib[ratio],
                line=dict(color=color, width=0.8, dash="dot"),
                annotation_text=f"Fib {ratio} ({fmt_price(fib[ratio], _is_kr)})",
                annotation_position="right",
                row=1, col=1,
            )

    # ── 스윙 마킹 ────────────────────────────────────────────────────────
    if len(result.swing_highs) > 0:
        fig.add_trace(go.Scatter(
            x=df.index[result.swing_highs], y=df["High"].values[result.swing_highs],
            mode="markers", name="Swing High",
            marker=dict(symbol="triangle-down", color="#FF6B6B", size=7),
        ), row=1, col=1)
    if len(result.swing_lows) > 0:
        fig.add_trace(go.Scatter(
            x=df.index[result.swing_lows], y=df["Low"].values[result.swing_lows],
            mode="markers", name="Swing Low",
            marker=dict(symbol="triangle-up", color="#4ECDC4", size=7),
        ), row=1, col=1)

    # ── 거래량 (분류 색상) + OBV (row=2) ─────────────────────────────────
    if "Volume" in df.columns:
        classifications = volume_signals.get("classifications")
        bar_colors = [_VOL_COLOR.get(c, "#888888")
                      for c in (classifications.values
                                if isinstance(classifications, pd.Series)
                                else ["#888888"] * len(df))]
        fig.add_trace(go.Bar(
            x=df.index, y=df["Volume"].values, name="Volume",
            marker_color=bar_colors,
            opacity=0.85,
            hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:,.0f}<extra></extra>",
        ), row=2, col=1, secondary_y=False)

        vavg = df["Volume"].rolling(20).mean()
        fig.add_trace(go.Scatter(
            x=df.index, y=vavg.values, name="Vol MA20",
            line=dict(color="#FFD700", width=1.0, dash="dot"),
        ), row=2, col=1, secondary_y=False)

        obv = volume_signals.get("obv")
        if isinstance(obv, pd.Series) and not obv.empty:
            fig.add_trace(go.Scatter(
                x=df.index, y=obv.values, name="OBV",
                line=dict(color="#B388FF", width=1.2),
            ), row=2, col=1, secondary_y=True)

    # ── 스토캐스틱 (row=3) ───────────────────────────────────────────────
    stoch = result.stochastic or {}
    sk = stoch.get("slow_k")
    sd = stoch.get("slow_d")
    if isinstance(sk, pd.Series) and not sk.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=sk.values, name="Slow %K",
            line=dict(color="#00BFFF", width=1.2),
        ), row=3, col=1)
    if isinstance(sd, pd.Series) and not sd.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=sd.values, name="Slow %D",
            line=dict(color="#FFD700", width=1.2, dash="dash"),
        ), row=3, col=1)
    fig.add_hline(y=80, line=dict(color="red",   width=0.8, dash="dot"), row=3, col=1)
    fig.add_hline(y=20, line=dict(color="green", width=0.8, dash="dot"), row=3, col=1)

    # ── MACD (5-20만 표출, 나머지는 expander) (row=4) ─────────────────────
    macd_5_20 = result.triple_macd.get("macd_5_20", {})
    line  = macd_5_20.get("line")
    sig_l = macd_5_20.get("signal")
    hist  = macd_5_20.get("hist")
    if isinstance(line, pd.Series) and not line.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=line.values, name="MACD",
            line=dict(color="#00BFFF", width=1.2),
        ), row=4, col=1)
    if isinstance(sig_l, pd.Series) and not sig_l.dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index, y=sig_l.values, name="Signal",
            line=dict(color="#FFD700", width=1.2, dash="dash"),
        ), row=4, col=1)
    if isinstance(hist, pd.Series) and not hist.dropna().empty:
        fig.add_trace(go.Bar(
            x=df.index, y=hist.values, name="Hist",
            marker_color=["#26A69A" if v >= 0 else "#EF5350" for v in hist.fillna(0).values],
            opacity=0.6,
        ), row=4, col=1)

    # ── 향후 전망 오버레이 (미래 가격 콘 + 핵심 가격선) ───────────────────
    if forecast:
        _overlay_forecast(fig, df, forecast, _is_kr)

    _apply_dark_layout(
        fig, height=920,
        xaxis_rangeslider_visible=False,
        legend_orientation="h",
        legend_yanchor="bottom",
        legend_y=1.02,
        legend_xanchor="right",
        legend_x=1,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── 향후 전망 종합 패널 ──────────────────────────────────────────────
    if forecast:
        _render_forecast_panel(forecast, _is_kr)

    # ── 거래량 신호 패널 ─────────────────────────────────────────────────
    if volume_signals:
        _render_volume_panel(volume_signals)

    # ── 패턴 + 매물대 ────────────────────────────────────────────────────
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown("##### 🔍 감지된 차트 패턴")
        if result.patterns:
            for p in result.patterns:
                if isinstance(p, dict):
                    icon = "🟢" if p.get("direction") == "bullish" else \
                           ("🔴" if p.get("direction") == "bearish" else "🟡")
                    confirmed_str = "✅ 확정" if p.get("confirmed") else "⏳ 미확정"
                    st.write(
                        f"{icon} **{p.get('type', '?')}** | "
                        f"신뢰도: {p.get('confidence', 0):.0%} | {confirmed_str} | "
                        f"목표가: {fmt_price(p.get('target_price', 0), _is_kr)}"
                    )
                else:  # dataclass-like
                    direction = getattr(p, "direction", "neutral")
                    icon = "🟢" if direction == "bullish" else ("🔴" if direction == "bearish" else "🟡")
                    confirmed = "✅ 확정" if getattr(p, "confirmed", False) else "⏳ 미확정"
                    st.write(
                        f"{icon} **{getattr(p, 'name', '?')}** | "
                        f"신뢰도: {getattr(p, 'confidence', 0):.0%} | {confirmed}"
                    )
        else:
            st.info("감지된 패턴 없음")

    with col_b:
        st.markdown("##### 📊 매물대 (Volume Profile)")
        vp = result.volume_profile
        poc = result.poc_price
        if isinstance(vp, pd.DataFrame) and not vp.empty:
            vp_fig = go.Figure()
            colors = []
            for is_poc, in_va in zip(vp["is_poc"], vp["in_value_area"]):
                if is_poc:
                    colors.append("#FFD700")
                elif in_va:
                    colors.append("#26A69A")
                else:
                    colors.append("#4A4A8A")
            vp_fig.add_trace(go.Bar(
                x=vp["volume"], y=vp["price_level"],
                orientation="h", name="Volume",
                marker_color=colors,
            ))
            _apply_dark_layout(
                vp_fig, height=420,
                xaxis_title="거래량", yaxis_title="가격",
                title=f"POC: {fmt_price(poc, _is_kr)}" if poc else "Volume Profile",
                showlegend=False,
            )
            st.plotly_chart(vp_fig, use_container_width=True)
        else:
            st.info("매물대 데이터 없음")

    # ── 3중 MACD expander ────────────────────────────────────────────────
    with st.expander("📉 3중 MACD 합의 분석"):
        macd_fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            subplot_titles=["MACD (5-20)", "MACD (5-40)", "MACD (20-40)"],
            vertical_spacing=0.08,
        )
        for key, row, c_line, c_sig in [
            ("macd_5_20",  1, "#00BFFF", "#FFD700"),
            ("macd_5_40",  2, "#4ECDC4", "#FFA500"),
            ("macd_20_40", 3, "#FF69B4", "#98FB98"),
        ]:
            m = result.triple_macd.get(key, {})
            for series_key, color, dash in [("line", c_line, None), ("signal", c_sig, "dash")]:
                s = m.get(series_key)
                if isinstance(s, pd.Series) and not s.dropna().empty:
                    macd_fig.add_trace(go.Scatter(
                        x=df.index, y=s.values, name=f"{series_key} {key}",
                        line=dict(color=color, width=1.2, dash=dash) if dash else dict(color=color, width=1.2),
                    ), row=row, col=1)
            h = m.get("hist")
            if isinstance(h, pd.Series) and not h.dropna().empty:
                macd_fig.add_trace(go.Bar(
                    x=df.index, y=h.values, name=f"Hist {key}",
                    marker_color=["#26A69A" if v >= 0 else "#EF5350" for v in h.fillna(0).values],
                    opacity=0.6,
                ), row=row, col=1)
        _apply_dark_layout(macd_fig, height=600, showlegend=False)
        bull_icon = {
            "TRIPLE_BULL": "🟢🟢🟢", "DUAL_BULL": "🟢🟢⬜",
            "DUAL_BEAR":   "🔴🔴⬜", "TRIPLE_BEAR": "🔴🔴🔴",
        }.get(result.triple_macd.get("consensus", ""), "🟡")
        st.info(
            f"**MACD 합의:** {bull_icon} {result.triple_macd.get('consensus', '-')} | "
            f"속임수 위험: {'⚠️ 있음' if result.triple_macd.get('false_signal_risk') else '✅ 없음'}"
        )
        st.plotly_chart(macd_fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# Tab 2 — 터틀 신호
# ════════════════════════════════════════════════════════════════════════════
def render_turtle_tab(result: AnalysisResult) -> None:
    t = result.turtle_signals
    _tk  = getattr(result, "ticker", "") or st.session_state.get("quant_ticker", "")
    _ikr = _tk.endswith(".KS") or _tk.endswith(".KQ")

    def _badge(val: bool, true_label: str, false_label: str) -> str:
        return f"✅ {true_label}" if val else f"❌ {false_label}"

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("20일 고가 돌파 (S1 진입)",  _badge(t.get("entry_20", False), "신호 발생!", "미발생"))
    col_b.metric("55일 고가 돌파 (S2 진입)",  _badge(t.get("entry_55", False), "신호 발생!", "미발생"))
    col_c.metric("10일 저가 이탈 (청산)",      _badge(t.get("exit_10",  False), "청산 신호!", "정상"))

    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("20일 최고가",   fmt_price(t.get('high_20d', 0), _ikr))
    col2.metric("55일 최고가",   fmt_price(t.get('high_55d', 0), _ikr))
    col3.metric("10일 최저가",   fmt_price(t.get('low_10d', 0), _ikr))
    col4.metric("S파동 단계",     str(t.get("s_wave_stage", "-")))

    vol_icon = "✅ 거래량 확인됨" if t.get("volume_confirmed") else "⚠️ 거래량 미확인"
    st.info(
        f"**거래량 상태:** {vol_icon}  "
        f"(당일 {t.get('vol_last', 0):,.0f}주 / 20일 평균 {t.get('vol_avg_20', 0):,.0f}주)"
    )



# ════════════════════════════════════════════════════════════════════════════
# Tab 3 — 자금관리
# ════════════════════════════════════════════════════════════════════════════
def render_risk_tab(result: AnalysisResult) -> None:
    ps = result.position_size
    current_p = float(result.df["Close"].iloc[-1])
    ticker = getattr(result, "ticker", "") or st.session_state.get("quant_ticker", "")
    is_kr = ticker.endswith(".KS") or ticker.endswith(".KQ")
    ccy = "KRW" if is_kr else "USD"

    st.subheader("💰 내 포트폴리오 자금관리")

    # 포트폴리오 로드
    state: Optional[PortfolioState] = st.session_state.get("my_portfolio") or load_portfolio()
    if state is None or (not state.holdings and state.cash_krw <= 0 and state.cash_usd <= 0):
        st.info("👈 '💼 내 포트폴리오' 탭에 보유 종목/현금을 먼저 등록해 주세요.")
        return

    fx = _get_fx_rate()

    # ── 포트폴리오 요약 ────────────────────────────────────────────────
    total_krw_pf = state.cash_krw + sum(
        float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "KRW"
    )
    total_usd_pf = state.cash_usd + sum(
        float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "USD"
    )
    total_krw_eq = total_krw_pf + total_usd_pf * fx

    sA, sB, sC, sD = st.columns(4)
    sA.metric("KRW 합계",   f"₩{total_krw_pf:,.0f}")
    sB.metric("USD 합계",   f"${total_usd_pf:,.2f}")
    sC.metric("환산 총액 (KRW)", f"₩{total_krw_eq:,.0f}")
    sD.metric("환율",       f"{fx:,.0f} ₩/$")
    st.divider()

    # ── 현재 종목 포지션 사이징 (선택 종목 기준) ──────────────────────
    st.caption(f"📌 현재 분석 종목: **{ticker}** · 아래는 이 종목의 포지션 사이징 지표입니다.")
    cash = state.cash_krw if is_kr else state.cash_usd
    held = sum(float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == ccy)
    total_used = cash + held
    if total_used <= 0:
        st.info(f"💡 {ccy} 자산이 비어 있어 기본값으로 계산됩니다.")

    col1, col2, col3 = st.columns(3)
    col1.metric("ATR (20일)",        fmt_price(ps.get('atr_20', 0), is_kr))
    col2.metric("1 Unit 매수 수량",   f"{ps.get('unit_shares', 0):,}주")
    col3.metric("1 Unit 금액",        fmt_price(ps.get('position_value', 0), is_kr))

    col4, col5, col6 = st.columns(3)
    col4.metric("총자산 대비 비중",    f"{ps.get('position_pct', 0):.2f}%")
    col5.metric("2N 손절가",          fmt_price(ps.get('trailing_stop', 0), is_kr))
    col6.metric("최대 4 Unit 금액",    fmt_price(ps.get('max_exposure', 0), is_kr))

    st.divider()

    # ── 보유 종목 요약 ────────────────────────────────────────────────
    if state.holdings:
        st.markdown("##### 📋 보유 종목별 현황")
        rows = []
        batch = st.session_state.get("batch_results") or {}
        for h in state.holdings:
            r = batch.get(h.ticker)
            cur = float(r.df["Close"].iloc[-1]) if r else h.avg_price
            val = cur * h.shares
            cost = h.avg_price * h.shares
            pnl_pct = (cur / h.avg_price - 1) * 100 if h.avg_price > 0 else 0.0
            rows.append({
                "종목명": h.name or lookup_name(h.ticker) or h.ticker,
                "티커": h.ticker,
                "보유수량": int(h.shares),
                "평균단가": round(h.avg_price, 2),
                "현재가": round(cur, 2),
                "평가금액": round(val, 2),
                "손익률(%)": round(pnl_pct, 2),
                "통화": h.currency,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.divider()

    if result.intrinsic_value is not None:
        st.subheader("📐 내재가치 분석 (Graham 공식)")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("현재 주가",   fmt_price(current_p, is_kr))
        col_b.metric("내재가치",    fmt_price(result.intrinsic_value, is_kr))
        disc = result.intrinsic_discount_pct or 0
        col_c.metric(
            "저평가 / 고평가",
            f"{'+' if disc >= 0 else ''}{disc:.1f}%",
            delta=f"{'저평가' if disc >= 0 else '고평가'}",
            delta_color="normal" if disc >= 0 else "inverse",
        )
        st.caption("내재가치 = (BPS × 1 + EPS × 1.5) / 2.5")
    else:
        st.info("내재가치: 재무 데이터 미조회 (yfinance BPS/EPS 누락)")


# ════════════════════════════════════════════════════════════════════════════
# Tab 4 — ML 예측
# ════════════════════════════════════════════════════════════════════════════
def render_ml_tab(ticker: str, df: pd.DataFrame) -> None:
    st.subheader("🤖 XGBoost + LightGBM 5:5 앙상블 예측")
    st.caption(f"예측 horizon: {PREDICTION_HORIZON_DAYS}일 후 종가 상승 확률")

    use_macro = st.checkbox(
        "거시(FRED) 피처 추가", value=False,
        help="ON → fed_funds, 10y, VIX 등 거시 시계열을 입력 피처에 병합",
    )

    if st.button("📊 모델 학습 + 예측", type="primary", use_container_width=True):
        macro_panel = None
        if use_macro:
            with st.spinner("FRED 매크로 데이터 로딩..."):
                try:
                    macro_panel = fetch_macro_panel(start=str(df.index[0].date()))
                    macro_feats = build_macro_features(macro_panel)
                except Exception as exc:
                    st.warning(f"매크로 데이터 미적용: {exc}")
                    macro_feats = None
        else:
            macro_feats = None

        with st.spinner("XGBoost + LightGBM 학습 중..."):
            try:
                model: MLModel = train_predictor(df, macro=macro_feats)
            except Exception as exc:
                st.error(f"학습 실패: {exc}")
                return

        st.session_state["ml_model"] = model
        st.session_state["ml_macro_feats"] = macro_feats

    model = st.session_state.get("ml_model")
    if model is None:
        st.info("👆 위 버튼을 눌러 모델을 학습시키세요.")
        return

    # ── 검증 메트릭 ──────────────────────────────────────────────────────
    m = model.metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Accuracy", f"{m.get('accuracy', 0):.3f}")
    col2.metric("AUC",           f"{m.get('auc', 0):.3f}")
    col3.metric("F1",            f"{m.get('f1', 0):.3f}")
    col4.metric("Base Rate",     f"{m.get('base_rate', 0):.3f}")
    st.caption(
        f"Train: {model.train_start} ~ {model.train_end} ({model.n_train} bars) | "
        f"Test: {model.test_start} ~ {model.test_end} ({model.n_test} bars)"
    )

    st.divider()

    # ── 다음 horizon 예측 ────────────────────────────────────────────────
    macro_feats_cached = st.session_state.get("ml_macro_feats")
    try:
        prob_up, signal = predict_next(model, df, macro=macro_feats_cached)
    except Exception as exc:
        st.error(f"예측 실패: {exc}")
        return

    col_a, col_b, col_c = st.columns(3)
    col_a.metric(f"{PREDICTION_HORIZON_DAYS}일 후 상승 확률", f"{prob_up:.1%}")
    sig_icon = {"BUY": "🟢", "HOLD": "🟡", "SELL": "🔴"}.get(signal, "⚪")
    col_b.metric("ML 시그널",  f"{sig_icon} {signal}")
    col_c.metric("티커",        ticker)

    # ── 피처 중요도 Top-15 ─────────────────────────────────────────────
    st.markdown("##### 🎯 Feature Importance (Top 15)")
    imp = model.feature_importance
    if imp is not None and not imp.empty:
        top = imp.head(15)
        imp_fig = go.Figure(go.Bar(
            x=top["mean"].values[::-1],
            y=top.index[::-1],
            orientation="h",
            marker_color="#00BFFF",
        ))
        _apply_dark_layout(
            imp_fig, height=480,
            xaxis_title="평균 중요도 (정규화)",
            yaxis_title="피처",
            showlegend=False,
        )
        st.plotly_chart(imp_fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# Tab 5 — 포트폴리오
# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
# Tab — 내 포트폴리오 (사용자 입력 + 영속화 + 일괄 분석)
# ════════════════════════════════════════════════════════════════════════════
def render_my_portfolio_tab() -> None:
    st.subheader("💼 내 포트폴리오")
    st.caption("현금 + 보유 종목을 입력해 디스크에 저장합니다. 저장된 데이터는 새로고침해도 유지됩니다.")

    # 세션 캐시 우선, 없으면 디스크에서 로드
    if "my_portfolio" not in st.session_state:
        st.session_state["my_portfolio"] = load_portfolio()
    state: PortfolioState = st.session_state["my_portfolio"]

    if state.updated_at:
        st.caption(f"📅 마지막 저장: {state.updated_at}")

    if getattr(state, "has_legacy_round", False):
        st.info("⚠ 분수 단위 보유 수량이 감지되어 정수로 반올림되었습니다. 저장하면 변경이 확정됩니다.")

    # ── 1) 현금 입력 ────────────────────────────────────────────────────
    st.markdown("##### 💵 현금 잔액")
    c_usd, c_krw = st.columns(2)
    new_cash_usd = c_usd.number_input(
        "현금 USD ($)", value=float(state.cash_usd), step=100.0, format="%.2f",
        key="my_cash_usd",
    )
    new_cash_krw = c_krw.number_input(
        "현금 KRW (₩)", value=float(state.cash_krw), step=100000.0, format="%.0f",
        key="my_cash_krw",
    )

    # ── 2) 보유 종목 입력 (data_editor) ─────────────────────────────────
    st.markdown("##### 📋 보유 종목")
    st.caption("티커 또는 종목명(예: '삼성전자', 'NVDA') 입력. 저장 시 정규 티커로 자동 변환됩니다.")

    if state.holdings:
        df_h = pd.DataFrame([{
            "종목명": h.name,
            "티커/종목명": h.ticker,
            "보유수량": int(h.shares),
            "평균단가": h.avg_price,
            "통화": h.currency,
        } for h in state.holdings])
    else:
        df_h = pd.DataFrame([{
            "종목명": "",
            "티커/종목명": "",
            "보유수량": 0,
            "평균단가": 0.0,
            "통화": "USD",
        }])

    edited = st.data_editor(
        df_h,
        num_rows="dynamic",
        use_container_width=True,
        key="my_holdings_editor",
        column_config={
            "종목명":      st.column_config.TextColumn("종목명", help="자동 채워지지만 직접 수정도 가능"),
            "티커/종목명": st.column_config.TextColumn("티커/종목명", help="예: NVDA, 005930.KS, 005930, 삼성전자"),
            "보유수량":    st.column_config.NumberColumn("보유수량", step=1, min_value=0, format="%d", help="정수만 입력 (USD/KRW 무관)"),
            "평균단가":    st.column_config.NumberColumn("평균단가", step=0.01, format="%.2f"),
            "통화":        st.column_config.SelectboxColumn("통화", options=["USD", "KRW"]),
        },
    )

    # 라이브 매칭 미리보기 — 셀 편집 시 자동 갱신
    preview_rows: List[Dict] = []
    for _, prow in edited.iterrows():
        raw_in = str(prow.get("티커/종목명") or "").strip()
        if not raw_in:
            continue
        out = try_resolve(raw_in)
        if out.ticker:
            status = "✅ 매칭"
        elif out.candidates:
            status = "⚠️ 후보 다수"
        else:
            status = "❌ 미매칭"
        preview_rows.append({
            "입력": raw_in,
            "→ 티커": out.ticker or "—",
            "종목명": out.name or "—",
            "상태": status,
            "후보": ", ".join(f"{n}({t})" for n, t in (out.candidates or [])[:5]) or "",
        })
    if preview_rows:
        st.caption("🔎 실시간 매칭 미리보기 (cell 편집 시 자동 갱신)")
        st.dataframe(pd.DataFrame(preview_rows), hide_index=True, use_container_width=True)

    # ── 3) 저장 / 일괄 분석 버튼 ────────────────────────────────────────
    bcol1, bcol2, bcol3 = st.columns([1, 1, 1])

    if bcol1.button("💾 저장", use_container_width=True, type="primary"):
        new_holdings: List[Holding] = []
        warnings: List[str] = []
        for _, row in edited.iterrows():
            raw = str(row.get("티커/종목명") or "").strip()
            if not raw:
                continue
            try:
                tkr = resolve_ticker(raw)
            except AmbiguousTickerError as exc:
                warnings.append(f"{raw}: 후보 다수 — {[n for n,_ in exc.candidates[:3]]} (구체적으로 입력)")
                continue
            except Exception as exc:
                warnings.append(f"{raw}: {exc}")
                continue

            shares    = int(round(float(row.get("보유수량") or 0)))
            avg_price = float(row.get("평균단가") or 0)
            ccy       = str(row.get("통화") or "USD")
            if ccy not in ("USD", "KRW"):
                ccy = "USD"
            nm = str(row.get("종목명") or "").strip() or lookup_name(tkr) or tkr

            new_holdings.append(Holding(
                ticker=tkr, shares=shares, avg_price=avg_price,
                currency=ccy, name=nm,
            ))

        state.cash_usd = float(new_cash_usd)
        state.cash_krw = float(new_cash_krw)
        state.holdings = new_holdings
        try:
            save_portfolio(state)
            st.session_state["my_portfolio"] = state
            st.success(f"저장 완료 — {state.updated_at}, 보유 {len(state.holdings)}종목")
        except Exception as exc:
            st.error(f"저장 실패: {exc}")
        for w in warnings:
            st.warning(w)
        st.rerun()

    if bcol2.button("📊 일괄 분석", use_container_width=True):
        if not state.holdings:
            st.warning("저장된 보유 종목이 없습니다. 먼저 입력 후 저장하세요.")
        else:
            tickers = [h.ticker for h in state.holdings]
            progress = st.progress(0.0, text="일괄 분석 시작...")

            def _cb(done: int, total: int, tk: str) -> None:
                try:
                    progress.progress(done / total, text=f"분석 {done}/{total}: {tk}")
                except Exception:
                    pass

            with st.spinner("일괄 분석 중..."):
                results = batch_analyze(
                    tickers,
                    total_assets=float(state.cash_usd) + float(state.cash_krw),
                    progress_cb=_cb,
                )
            progress.empty()
            st.session_state["batch_results"] = results
            st.success(f"분석 완료: {len(results)}/{len(tickers)} 종목 성공")

            # 자동 ML 예측
            ml_progress = st.progress(0.0, text="ML 예측 시작...")
            for idx, h in enumerate(state.holdings):
                r = results.get(h.ticker)
                if r is None or r.df is None or r.df.empty:
                    continue
                ml_key = f"ml_pred_{h.ticker}"
                try:
                    ml_progress.progress((idx + 1) / len(state.holdings), text=f"ML 예측 {idx+1}/{len(state.holdings)}: {h.ticker}")
                    model = train_predictor(r.df)
                    prob_up, ml_signal = predict_next(model, r.df)
                    st.session_state[ml_key] = {
                        "prob_up": float(prob_up),
                        "signal":  str(ml_signal),
                        "metrics": dict(model.metrics),
                    }
                except Exception:
                    pass
            ml_progress.empty()
            st.success("ML 예측 완료")

    bcol3.markdown(
        "<small>📦 포트폴리오 최적화는 옆 탭에서 자동으로 이 보유 종목을 사용합니다.</small>",
        unsafe_allow_html=True,
    )

    # ── 4) 일괄 분석 결과 표시 ──────────────────────────────────────────
    results: Dict[str, AnalysisResult] = st.session_state.get("batch_results", {}) or {}
    if state.holdings and results:
        st.divider()
        st.markdown("##### 📊 보유 종목 일괄 요약")

        rows = []
        for h in state.holdings:
            r = results.get(h.ticker)
            if r is None:
                rows.append({
                    "종목": h.name or h.ticker, "티커": h.ticker,
                    "신호": "—", "점수": None,
                    "현재가": None, "평가금액": None, "손익": None, "손익률(%)": None,
                    "통화": h.currency,
                    "거래량 분류": "—", "향후 방향": "—",
                })
                continue
            try:
                cur = float(r.df["Close"].iloc[-1])
            except Exception:
                cur = 0.0
            value = cur * h.shares
            cost  = h.avg_price * h.shares
            pnl   = value - cost
            pnl_pct = (cur / h.avg_price - 1) * 100 if h.avg_price > 0 else 0.0

            vol_class = ""
            if r.volume_signals and r.volume_signals.get("latest"):
                vol_class = r.volume_signals["latest"].get("bar_class", "")

            forecast_dir = "—"
            if r.forecast:
                forecast_dir = r.forecast.get("direction", "—")

            rows.append({
                "종목": h.name or h.ticker,
                "티커": h.ticker,
                "신호": f"{SIGNAL_ICONS.get(r.signal, '⬜')} {r.signal}",
                "점수": round(r.overall_score, 1),
                "현재가": round(cur, 2),
                "평균단가": round(h.avg_price, 2),
                "보유수량": int(h.shares),
                "평가금액": round(value, 2),
                "손익": round(pnl, 2),
                "손익률(%)": round(pnl_pct, 2),
                "통화": h.currency,
                "거래량 분류": vol_class,
                "향후 방향": forecast_dir,
            })

        df_summary = pd.DataFrame(rows)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # ── 통화별 합계 (환산 안 함) ───────────────────────────────────
        st.markdown("##### 🧮 통화별 합계 (환산 안 함)")
        for ccy in ("USD", "KRW"):
            sub_holdings = [h for h in state.holdings if h.currency == ccy]
            if not sub_holdings:
                continue
            cost_total = sum(h.shares * h.avg_price for h in sub_holdings)
            value_total = 0.0
            for h in sub_holdings:
                r = results.get(h.ticker)
                if r is None:
                    continue
                try:
                    value_total += float(r.df["Close"].iloc[-1]) * h.shares
                except Exception:
                    pass
            cash_amt = state.cash_usd if ccy == "USD" else state.cash_krw
            pnl_total = value_total - cost_total
            pnl_pct = (value_total / cost_total - 1) * 100 if cost_total > 0 else 0.0

            _ikr2 = ccy == "KRW"
            cA, cB, cC, cD = st.columns(4)
            cA.metric(f"{ccy} 평가금액", fmt_price(value_total, _ikr2))
            cB.metric(f"{ccy} 원가",     fmt_price(cost_total, _ikr2))
            cC.metric(f"{ccy} 손익",     fmt_price(abs(pnl_total), _ikr2) if pnl_total >= 0 else f"-{fmt_price(abs(pnl_total), _ikr2)}", delta=f"{pnl_pct:+.2f}%")
            cD.metric(f"{ccy} 현금",     fmt_price(cash_amt, _ikr2))

        # ── 종목별 상세 액션 ──────────────────────────────────────────
        st.markdown("##### 🔬 종목별 상세 액션")
        for h in state.holdings:
            r = results.get(h.ticker)
            with st.expander(f"{h.name or h.ticker}  ({h.ticker}) — 신호: {(r.signal if r else '—')}", expanded=False):
                if r is None:
                    st.warning("분석 결과 없음 (페치 실패).")
                    continue

                ec1, ec2, ec3 = st.columns([1, 1, 2])
                cur = float(r.df["Close"].iloc[-1])
                _h_ikr = h.ticker.endswith(".KS") or h.ticker.endswith(".KQ")
                ec1.metric("현재가",       fmt_price(cur, _h_ikr))
                ec1.metric("종합점수",     f"{r.overall_score:.1f}/100")

                ec2.metric("ATR(20)",     fmt_price(r.position_size.get('atr_20', 0), _h_ikr))
                ec2.metric("2N 손절가",   fmt_price(r.position_size.get('trailing_stop', 0), _h_ikr))

                # 향후 전망
                fc = r.forecast or {}
                if fc:
                    ec3.markdown(f"**향후 전망**: {fc.get('headline', '-')}")
                    kl = fc.get("key_levels") or {}
                    ec3.caption(
                        f"🎯 목표 {fmt_price(kl.get('target', 0), _h_ikr)} · "
                        f"저항 {fmt_price(kl.get('resistance', 0), _h_ikr)} · "
                        f"지지 {fmt_price(kl.get('support', 0), _h_ikr)} · "
                        f"손절 {fmt_price(kl.get('stop_loss', 0), _h_ikr)}"
                    )

                bA, bB = st.columns(2)
                if bA.button("📈 차트분석 탭으로 보내기", key=f"deep_{h.ticker}", use_container_width=True):
                    st.session_state["quant_result"] = r
                    st.session_state["quant_ticker"] = h.ticker
                    st.session_state.pop("ml_model", None)
                    st.info("✅ '📈 차트분석' 탭으로 이동해 결과를 확인하세요.")

                ml_key = f"ml_pred_{h.ticker}"
                if bB.button("🤖 ML 예측 (5일후 상승확률)", key=f"ml_{h.ticker}", use_container_width=True):
                    with st.spinner(f"{h.ticker} ML 학습 + 예측 중..."):
                        try:
                            model = train_predictor(r.df)
                            prob_up, ml_signal = predict_next(model, r.df)
                            st.session_state[ml_key] = {
                                "prob_up": float(prob_up),
                                "signal":  str(ml_signal),
                                "metrics": dict(model.metrics),
                            }
                        except Exception as exc:
                            st.error(f"ML 실패: {exc}")

                cached_ml = st.session_state.get(ml_key)
                if cached_ml:
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("상승 확률(5일)", f"{cached_ml['prob_up']:.1%}")
                    sig_icon = {"BUY": "🟢", "HOLD": "🟡", "SELL": "🔴"}.get(cached_ml["signal"], "⚪")
                    mc2.metric("ML 시그널", f"{sig_icon} {cached_ml['signal']}")
                    mc3.metric("Test AUC", f"{cached_ml['metrics'].get('auc', 0):.3f}")

    elif state.holdings and not results:
        st.info("👆 위 `📊 일괄 분석` 버튼을 눌러 보유 종목 분석을 시작하세요.")


_THEME_FUNCTIONS = {
    "가치+추세+거래량": scan_value_trend_volume,
    "모멘텀 돌파":     scan_momentum_breakout,
    "딥 밸류":         scan_deep_value,
}


def _gather_scanner_picks(
    themes: List[str],
    market: str,
    top_n: int,
    min_score: float,
    min_vol_ratio: float,
    min_value_disc: float,
    universe_limit: int,
) -> Tuple[List[str], Dict[str, str]]:
    """
    선택된 테마들을 차례로 스캔 → 종목별 best score 기준 상위 top_n 추출.

    Returns:
        (tickers, name_map). name_map: ticker -> 종목명
    """
    if not themes:
        return [], {}

    best_score: Dict[str, float] = {}
    name_map: Dict[str, str] = {}
    theme_of: Dict[str, str] = {}

    for theme in themes:
        fn = _THEME_FUNCTIONS.get(theme)
        if fn is None:
            continue
        kwargs = dict(market=market, limit=universe_limit if universe_limit > 0 else None,
                      min_score=min_score)
        if theme == "가치+추세+거래량":
            kwargs["min_value_discount"] = float(min_value_disc)
            kwargs["min_volume_ratio"]   = float(min_vol_ratio)
        elif theme == "모멘텀 돌파":
            kwargs["min_volume_ratio"]   = float(min_vol_ratio)
        elif theme == "딥 밸류":
            kwargs["min_value_discount"] = float(min_value_disc)
        try:
            res = fn(**kwargs)
        except Exception as exc:
            st.warning(f"테마 '{theme}' 스캔 실패: {exc}")
            continue
        df_t = res.to_dataframe(only_passed=True)
        if df_t.empty:
            continue
        for _, row in df_t.head(top_n).iterrows():
            tkr = str(row.get("ticker", ""))
            sc  = float(row.get("overall_score", 0.0))
            if not tkr:
                continue
            if sc > best_score.get(tkr, -1.0):
                best_score[tkr] = sc
                name_map[tkr] = str(row.get("name", ""))
                theme_of[tkr] = theme

    # 점수 내림차순 → 테마별 top_n×len(themes) 만큼 후보 노출
    ordered = sorted(best_score.keys(), key=lambda t: -best_score[t])
    return ordered, name_map


def render_portfolio_tab() -> None:
    st.subheader("📦 포트폴리오 최적화 v2 — 내 포트폴리오 기준 추천")
    st.caption("내 포트폴리오 + 리스크 프로필 + 테마 스캐너로 추천 포트폴리오를 산출합니다.")

    # ────────────────────────────────────────────────────────────────────
    # Step 1 — 보유 포트폴리오 로드
    # ────────────────────────────────────────────────────────────────────
    st.markdown("##### 1️⃣ 내 포트폴리오 로드")
    state: PortfolioState = st.session_state.get("my_portfolio") or load_portfolio()
    if not state.holdings and (state.cash_usd <= 0 and state.cash_krw <= 0):
        st.info("👈 먼저 '💼 내 포트폴리오' 탭에 보유 종목/현금을 등록해 주세요.")
        return

    # 통화별 평가합계
    val_usd = sum(float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "USD")
    val_krw = sum(float(h.shares) * float(h.avg_price) for h in state.holdings if h.currency == "KRW")
    total_usd = state.cash_usd + val_usd
    total_krw = state.cash_krw + val_krw

    s1c1, s1c2, s1c3, s1c4 = st.columns(4)
    s1c1.metric("USD 합계",          f"${total_usd:,.0f}")
    s1c2.metric("KRW 합계",          f"₩{total_krw:,.0f}")
    s1c3.metric("보유 종목 수",      f"{len(state.holdings)}")
    s1c4.metric("저장 시각",         state.updated_at or "-")

    # USD 비중에 따라 추천 시장 자동 결정 (실시간 환율 사용, 5분 캐시)
    fx_kr_per_usd = _get_fx_rate()
    total_in_krw = total_krw + total_usd * fx_kr_per_usd
    usd_share = (total_usd * fx_kr_per_usd) / total_in_krw if total_in_krw > 0 else 0.0
    auto_market = "BOTH" if usd_share >= 0.30 else "KOSPI"
    st.caption(
        f"💱 실시간 환율 {fx_kr_per_usd:,.0f} KRW/USD · USD 비중 약 {usd_share:.0%} → 추천 시장 자동 = **{auto_market}** "
        f"(USD ≥ 30%면 KR+US 혼합, 미만이면 KR 위주)"
    )

    st.divider()

    # ────────────────────────────────────────────────────────────────────
    # Step 2 — 리스크 프로필
    # ────────────────────────────────────────────────────────────────────
    st.markdown("##### 2️⃣ 리스크 프로필 선택")
    risk_profile = st.radio(
        "투자 성향",
        ["안정", "중립", "공격"],
        index=1,
        horizontal=True,
        help=(
            "안정: 변동성 최소화, 자산당 2~25% 분산. "
            "중립: Sharpe 최대화, 목표 연 12%. "
            "공격: 목표 연 25%, 자산당 최대 50%."
        ),
    )
    cfg = PROFILE_CONFIG[risk_profile]
    st.caption(
        f"⚙️ {risk_profile} = bounds {cfg['bounds']} · 목표수익 "
        f"{(str(int(cfg['target_return']*100))+'%') if cfg['target_return'] else '없음 (MinVar)'} · "
        f"목표변동성 {cfg['target_volatility']:.0%} · cov={cfg['cov_method']} · "
        f"primary={cfg['primary']}"
    )

    st.divider()

    # ────────────────────────────────────────────────────────────────────
    # Step 3 — 테마 + KR 스캐너 설정
    # ────────────────────────────────────────────────────────────────────
    st.markdown("##### 3️⃣ 테마 추천 (KR 스캐너 통합)")
    st.info("💡 **KRW 자금 → 한국 주식만 · USD 자금 → 미국 주식만** 투자합니다.")
    s3c1, s3c2 = st.columns([2, 1])
    with s3c1:
        themes = st.multiselect(
            "테마 (KR 스캐너용)",
            ["가치+추세+거래량", "모멘텀 돌파", "딥 밸류"],
            default=["모멘텀 돌파"],
            help="여러 테마를 선택하면 종합 점수 기준으로 통합됩니다.",
        )
    with s3c2:
        kr_market = st.selectbox("KR 스캐너 시장", ["KOSPI", "KOSDAQ", "BOTH"], index=0)

    s3d1, s3d2, s3d3 = st.columns(3)
    top_n = s3d1.slider("테마별 추천 수", 3, 15, 5, key="opt_top_n")
    universe_limit = s3d2.number_input(
        "KR 유니버스 제한 (0=전체, 권장 100~300)",
        min_value=0, max_value=2000, step=50, value=150,
    )
    min_score_pf = s3d3.slider("스캐너 최소 점수", 0, 100, 40, key="opt_min_score")

    s3e1, s3e2 = st.columns(2)
    min_vol_ratio_pf  = s3e1.slider("거래량 비율 (×20일평균)", 1.0, 5.0, 1.2, step=0.1)
    min_value_disc_pf = s3e2.slider("저평가율 (%)", 0, 50, 10)

    st.divider()

    # ────────────────────────────────────────────────────────────────────
    # Step 4–5 — 유니버스 빌드 + 최적화 실행 (KR / US 분리)
    # ────────────────────────────────────────────────────────────────────
    st.markdown("##### 4️⃣ 유니버스 빌드 + 5️⃣ 최적화 실행")
    period_years_pf = st.slider("학습 기간 (년)", 1, 5, 2, key="opt_years")

    if st.button("🚀 추천 포트폴리오 산출 (KR+US 분리)", type="primary", use_container_width=True):
        end   = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=365 * period_years_pf)).strftime("%Y-%m-%d")

        # ── KR 유니버스 (KRW 보유 + KR 스캐너) ──────────────────────
        kr_held = [h.ticker for h in state.holdings
                   if h.currency == "KRW" or h.ticker.endswith((".KS", ".KQ"))]
        with st.spinner("KR 스캐너 실행 중..."):
            kr_scanner, kr_name_map = _gather_scanner_picks(
                themes=themes, market=kr_market, top_n=top_n,
                min_score=min_score_pf, min_vol_ratio=min_vol_ratio_pf,
                min_value_disc=min_value_disc_pf, universe_limit=int(universe_limit),
            )
        kr_universe = list(dict.fromkeys(kr_held + kr_scanner))

        # ── US 유니버스 (USD 보유 + DEFAULT_US_UNIVERSE) ─────────────
        us_held = [h.ticker for h in state.holdings
                   if h.currency == "USD" and not h.ticker.endswith((".KS", ".KQ"))]
        us_candidates = [t for t in DEFAULT_US_UNIVERSE if t not in us_held]
        us_universe = list(dict.fromkeys(us_held + us_candidates))
        us_name_map = {t: (lookup_name(t) or t) for t in us_universe}

        # 미리보기
        src_kr = {t: ("보유" if t in kr_held else "스캐너") for t in kr_universe}
        src_us = {t: ("보유" if t in us_held else "후보") for t in us_universe}
        prev_kr = pd.DataFrame([{"티커": t, "종목명": lookup_name(t) or kr_name_map.get(t, ""), "출처": src_kr[t]} for t in kr_universe])
        prev_us = pd.DataFrame([{"티커": t, "종목명": us_name_map.get(t, ""), "출처": src_us[t]} for t in us_universe])
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**🇰🇷 KR 유니버스**")
            st.dataframe(prev_kr, hide_index=True, use_container_width=True)
        with col_p2:
            st.markdown("**🇺🇸 US 유니버스**")
            st.dataframe(prev_us, hide_index=True, use_container_width=True)

        # ── KR 최적화 ────────────────────────────────────────────────
        fr_kr: Optional[FrontierResult] = None
        if len(kr_universe) >= 2:
            with st.spinner(f"KR {len(kr_universe)}개 수익률 페치..."):
                try:
                    kr_returns = fetch_daily_returns(kr_universe, start=start, end=end)
                except Exception as exc:
                    st.warning(f"KR 데이터 로딩 실패: {exc}")
                    kr_returns = None
            if kr_returns is not None and kr_returns.shape[1] >= 2:
                with st.spinner(f"KR {risk_profile} 최적화..."):
                    try:
                        fr_kr = optimize_for_profile(kr_returns, risk_profile)
                    except Exception as exc:
                        st.warning(f"KR 최적화 실패: {exc}")
            else:
                st.warning("KR 유효 자산 부족으로 최적화 생략.")
        else:
            st.warning("KR 유니버스가 2개 미만 — 보유 종목을 추가하거나 스캐너 조건을 완화하세요.")

        # ── US 최적화 ────────────────────────────────────────────────
        fr_us: Optional[FrontierResult] = None
        if len(us_universe) >= 2:
            with st.spinner(f"US {len(us_universe)}개 수익률 페치..."):
                try:
                    us_returns = fetch_daily_returns(us_universe, start=start, end=end)
                except Exception as exc:
                    st.warning(f"US 데이터 로딩 실패: {exc}")
                    us_returns = None
            if us_returns is not None and us_returns.shape[1] >= 2:
                with st.spinner(f"US {risk_profile} 최적화..."):
                    try:
                        fr_us = optimize_for_profile(us_returns, risk_profile)
                    except Exception as exc:
                        st.warning(f"US 최적화 실패: {exc}")
            else:
                st.warning("US 유효 자산 부족으로 최적화 생략.")

        st.session_state["pf_kr_result"]    = fr_kr
        st.session_state["pf_us_result"]    = fr_us
        st.session_state["pf_kr_universe"]  = kr_universe
        st.session_state["pf_us_universe"]  = us_universe
        st.session_state["pf_kr_name_map"]  = kr_name_map
        st.session_state["pf_us_name_map"]  = us_name_map
        st.session_state["pf_profile"]      = risk_profile
        st.session_state["pf_themes"]       = themes

    fr_kr: Optional[FrontierResult] = st.session_state.get("pf_kr_result")
    fr_us: Optional[FrontierResult] = st.session_state.get("pf_us_result")

    if fr_kr is None and fr_us is None:
        st.info("👆 위 '추천 포트폴리오 산출' 버튼을 눌러 시작하세요.")
        return

    profile_used  = st.session_state.get("pf_profile", risk_profile)
    kr_name_map   = st.session_state.get("pf_kr_name_map", {})
    us_name_map   = st.session_state.get("pf_us_name_map", {})
    held_map = {h.ticker: h for h in state.holdings}

    def _render_side(
        fr: FrontierResult,
        ccy: str,
        total_budget: float,
        name_map_side: Dict[str, str],
        flag: str,
    ) -> Dict:
        """EF 차트 + 리밸런싱 플랜 렌더링 (KR / US 공용)."""
        primary = select_primary_portfolio(fr, profile_used)
        if primary is None or primary.weights is None or primary.weights.empty:
            st.error("대표 포트폴리오 산출 실패.")
            return {}

        st.caption(f"대표: **{primary.name}** · 기대수익 {primary.expected_return:.2%} · 변동성 {primary.volatility:.2%} · Sharpe {primary.sharpe:.3f}")

        # EF 차트
        ef_fig = go.Figure()
        ef_fig.add_trace(go.Scatter(
            x=fr.frontier_vols, y=fr.frontier_returns,
            mode="lines+markers", name="Efficient Frontier",
            line=dict(color="#00BFFF", width=2), marker=dict(size=4),
        ))
        for pf, color, sym in [
            (fr.max_sharpe,    "#FFD700", "star"),
            (fr.min_variance,  "#26A69A", "diamond"),
            (fr.target_return, "#FF69B4", "circle"),
            (fr.risk_parity,   "#FFA500", "square"),
        ]:
            if pf is None:
                continue
            ef_fig.add_trace(go.Scatter(
                x=[pf.volatility], y=[pf.expected_return],
                mode="markers+text", name=pf.name,
                marker=dict(symbol=sym, size=14, color=color, line=dict(color="white", width=1)),
                text=[pf.name], textposition="top center",
            ))
        for tkr in fr.tickers:
            sigma = float(np.sqrt(fr.cov.loc[tkr, tkr]))
            mu_i  = float(fr.mu[tkr])
            nm    = name_map_side.get(tkr) or lookup_name(tkr) or tkr
            ef_fig.add_trace(go.Scatter(
                x=[sigma], y=[mu_i], mode="markers+text",
                marker=dict(size=8, color="#888"), text=[nm],
                textposition="bottom center", name=tkr, showlegend=False,
            ))
        _apply_dark_layout(ef_fig, height=460,
            xaxis_title="연환산 변동성 (σ)", yaxis_title="연환산 기대수익률 (μ)",
            title=f"효율적 투자선 [{flag}] — {profile_used}",
        )
        st.plotly_chart(ef_fig, use_container_width=True)

        # 최신가 조회
        last_prices: Dict[str, float] = {}
        for t in primary.weights.index:
            br = (st.session_state.get("batch_results") or {}).get(t)
            if br is not None:
                try:
                    last_prices[t] = float(br.df["Close"].iloc[-1])
                    continue
                except Exception:
                    pass
            try:
                from quant.data_loader import fetch_ohlcv
                df_one = fetch_ohlcv(t,
                    start=(datetime.today() - timedelta(days=14)).strftime("%Y-%m-%d"),
                    end=datetime.today().strftime("%Y-%m-%d"),
                )
                if df_one is not None and not df_one.empty:
                    last_prices[t] = float(df_one["Close"].iloc[-1])
            except Exception:
                last_prices[t] = 0.0

        # 리밸런싱 플랜
        plan_rows = []
        total_buy, total_sell = 0.0, 0.0
        for t, w in primary.weights.items():
            wf = float(w)
            if wf <= 1e-6:
                continue
            cur_price = float(last_prices.get(t, 0.0) or 0.0)
            h = held_map.get(t)
            cur_shares = int(h.shares) if h else 0
            cur_value = cur_shares * cur_price
            tgt_value = total_budget * wf
            delta_value = tgt_value - cur_value
            delta_shares = int(delta_value / cur_price) if cur_price > 0 else 0
            action = "BUY" if delta_shares > 0 else ("SELL" if delta_shares < 0 else "HOLD")
            if delta_shares > 0: total_buy  += delta_shares * cur_price
            else:                total_sell += -delta_shares * cur_price
            plan_rows.append({
                "티커": t,
                "종목명": (h.name if h else "") or name_map_side.get(t) or lookup_name(t) or t,
                "출처": "보유" if h else "추천",
                "목표비중": f"{wf:.2%}",
                "현재수량": cur_shares,
                f"현재가({ccy})": round(cur_price, 4 if ccy == "USD" else 0),
                f"현재가치({ccy})": round(cur_value, 2),
                f"목표가치({ccy})": round(tgt_value, 2),
                "Δ수량": delta_shares,
                f"Δ가치({ccy})": round(delta_value, 2),
                "액션": action,
            })

        plan_df = pd.DataFrame(plan_rows).sort_values("목표비중", ascending=False)
        st.dataframe(plan_df, use_container_width=True, hide_index=True)
        _rec_ikr = ccy == "KRW"
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric(f"매수 합계 ({ccy})", fmt_price(total_buy, _rec_ikr))
        pc2.metric(f"매도 합계 ({ccy})", fmt_price(total_sell, _rec_ikr))
        net = total_sell - total_buy
        pc3.metric(f"순 현금 변화 ({ccy})", fmt_price(abs(net), _rec_ikr) if net >= 0 else f"-{fmt_price(abs(net), _rec_ikr)}")

        return {
            "weights": {t: float(w) for t, w in primary.weights.items() if float(w) > 1e-6},
            "tickers": [t for t, w in primary.weights.items() if float(w) > 1e-6],
            "primary_name": primary.name,
            "expected_return": float(primary.expected_return),
            "volatility": float(primary.volatility),
            "sharpe": float(primary.sharpe),
        }

    # ── 🇰🇷 KRW 포트폴리오 섹션 ─────────────────────────────────────────
    kr_rec = {}
    if fr_kr is not None:
        st.markdown("---")
        st.markdown("#### 🇰🇷 원화(KRW) 포트폴리오")
        st.caption(f"운용 예산: ₩{total_krw:,.0f}")
        kr_rec = _render_side(fr_kr, "KRW", total_krw, kr_name_map, "🇰🇷")

    # ── 🇺🇸 USD 포트폴리오 섹션 ─────────────────────────────────────────
    us_rec = {}
    if fr_us is not None:
        st.markdown("---")
        st.markdown("#### 🇺🇸 달러(USD) 포트폴리오")
        st.caption(f"운용 예산: ${total_usd:,.2f}")
        us_rec = _render_side(fr_us, "USD", total_usd, us_name_map, "🇺🇸")

    # 세션 저장 (백테스트용 — KR+US 합산)
    if kr_rec or us_rec:
        all_tickers = list({*kr_rec.get("tickers", []), *us_rec.get("tickers", [])})
        all_weights = {**kr_rec.get("weights", {}), **us_rec.get("weights", {})}
        st.session_state["recommended_portfolio"] = {
            "profile":         profile_used,
            "themes":          st.session_state.get("pf_themes", []),
            "weights":         all_weights,
            "tickers":         all_tickers,
            "primary_name":    f"KR:{kr_rec.get('primary_name','—')} / US:{us_rec.get('primary_name','—')}",
            "expected_return": (kr_rec.get("expected_return", 0) + us_rec.get("expected_return", 0)) / max(1, int(bool(kr_rec)) + int(bool(us_rec))),
            "volatility":      (kr_rec.get("volatility", 0) + us_rec.get("volatility", 0)) / max(1, int(bool(kr_rec)) + int(bool(us_rec))),
            "sharpe":          (kr_rec.get("sharpe", 0) + us_rec.get("sharpe", 0)) / max(1, int(bool(kr_rec)) + int(bool(us_rec))),
            "created_at":      datetime.now().isoformat(timespec="seconds"),
        }
        st.success("✅ 추천 포트폴리오를 저장했습니다 — '🔄 백테스트' 탭에서 과거 성과를 확인하세요.")


# ════════════════════════════════════════════════════════════════════════════
# Tab 6 — 백테스트
# ════════════════════════════════════════════════════════════════════════════
def _fetch_close_panel(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """추천 포트폴리오 백테스트용 — 다종목 종가 패널을 한 번에 페치."""
    from quant.data_loader import fetch_ohlcv
    cols = {}
    for t in tickers:
        try:
            df_t = fetch_ohlcv(t, start=start, end=end)
            if df_t is not None and not df_t.empty and "Close" in df_t.columns:
                cols[t] = df_t["Close"]
        except Exception as exc:
            logger_warn = f"fetch fail {t}: {exc}"
        # silently skip on failure
    if not cols:
        return pd.DataFrame()
    return pd.concat(cols, axis=1)


def render_backtest_tab(ticker: str, df: pd.DataFrame) -> None:
    st.subheader("🔄 전략 비교 백테스트")
    st.caption(
        f"수수료 {BACKTEST_COMMISSION:.3%} + 슬리피지 {BACKTEST_SLIPPAGE:.3%} (왕복 ≈ "
        f"{(BACKTEST_COMMISSION + BACKTEST_SLIPPAGE) * 2:.3%})"
    )

    rec = st.session_state.get("recommended_portfolio")
    rec_available = bool(rec and rec.get("tickers"))

    if rec_available:
        st.info(
            f"💡 추천 포트폴리오 사용 가능 — 프로필 **{rec.get('profile', '?')}** · "
            f"{len(rec.get('tickers', []))}종목 · 산출 {rec.get('created_at', '')}"
        )
    else:
        st.caption("ℹ️ 추천 포트폴리오 전략을 사용하려면 먼저 '📦 포트폴리오 최적화' 탭에서 산출하세요.")

    rec_options = ["추천 포트폴리오 (분기 리밸·고정가중)", "추천 포트폴리오 (Walk-forward 재최적화)"]
    single_options = ["BuyHold", "Turtle(20/10)", "Turtle(55/20)", "MA_Cross(20/60)", "ATR_Breakout(20)"]

    col_a, col_b = st.columns([2, 1])
    with col_a:
        # 추천 옵션은 rec_available일 때만 노출
        all_strategies = (rec_options if rec_available else []) + single_options
        default_strats = (["추천 포트폴리오 (분기 리밸·고정가중)"] if rec_available else []) \
                         + ["BuyHold", "Turtle(20/10)"]
        strategies = st.multiselect(
            "비교할 전략",
            all_strategies,
            default=default_strats,
        )
    with col_b:
        # 내 포트폴리오 총액을 기본 초기 자본으로 사용
        _pf_state = st.session_state.get("my_portfolio") or load_portfolio()
        _fx = _get_fx_rate()
        _pf_total = int(
            float(_pf_state.cash_krw)
            + sum(float(h.shares) * float(h.avg_price) for h in _pf_state.holdings if h.currency == "KRW")
            + (float(_pf_state.cash_usd) + sum(float(h.shares) * float(h.avg_price) for h in _pf_state.holdings if h.currency == "USD")) * _fx
        ) if _pf_state else int(BACKTEST_INITIAL_CASH)
        _default_cash = _pf_total if _pf_total > 0 else int(BACKTEST_INITIAL_CASH)
        initial_cash = st.number_input(
            "초기 자본 (내 포트폴리오 총액 자동 반영)",
            value=_default_cash, step=1_000_000, format="%d",
        )

    benchmark_label = st.selectbox(
        "벤치마크 (자산 곡선에 오버레이)",
        ["없음", "^KS11 (KOSPI)", "SPY (S&P 500)"],
        index=0,
    )

    if st.button("▶ 백테스트 실행", type="primary", use_container_width=True):
        results: List[BacktestResult] = []
        rec_period_years = 5  # 추천 포트폴리오 기본 5년 백테스트

        with st.spinner("백테스팅 진행 중..."):
            try:
                # ── 단일종목 전략 ─────────────────────────────────────
                if "BuyHold" in strategies:
                    results.append(run_buy_hold(df, initial_cash=initial_cash))
                if "Turtle(20/10)" in strategies:
                    results.append(run_turtle_backtest(df, 20, 10, initial_cash=initial_cash))
                if "Turtle(55/20)" in strategies:
                    results.append(run_turtle_backtest(df, 55, 20, use_55d_filter=True, initial_cash=initial_cash))
                if "MA_Cross(20/60)" in strategies:
                    results.append(run_ma_crossover_backtest(df, 20, 60, initial_cash=initial_cash))
                if "ATR_Breakout(20)" in strategies:
                    results.append(run_atr_breakout_backtest(df, 20, initial_cash=initial_cash))

                # ── 추천 포트폴리오 전략 ─────────────────────────────
                rec_close: Optional[pd.DataFrame] = None
                if rec_available and (
                    "추천 포트폴리오 (분기 리밸·고정가중)" in strategies
                    or "추천 포트폴리오 (Walk-forward 재최적화)" in strategies
                ):
                    end   = datetime.today().strftime("%Y-%m-%d")
                    start = (datetime.today() - timedelta(days=365 * rec_period_years)).strftime("%Y-%m-%d")
                    with st.spinner(f"{len(rec['tickers'])}개 종목 5년치 종가 페치..."):
                        rec_close = _fetch_close_panel(rec["tickers"], start, end)

                if "추천 포트폴리오 (분기 리밸·고정가중)" in strategies and rec_close is not None and not rec_close.empty:
                    results.append(run_recommended_fixed(
                        rec_close, weights=rec["weights"],
                        initial_cash=initial_cash, rebalance_freq="Q",
                    ))

                if "추천 포트폴리오 (Walk-forward 재최적화)" in strategies and rec_close is not None and not rec_close.empty:
                    results.append(run_recommended_walkforward(
                        rec_close, profile=rec.get("profile", "중립"),
                        lookback_years=2, rebalance_freq="Q",
                        initial_cash=initial_cash,
                    ))
            except Exception as exc:
                st.error(f"백테스트 실패: {exc}")
                return

        # ── 벤치마크 오버레이 ───────────────────────────────────────
        bench_curve: Optional[pd.Series] = None
        bench_name = ""
        if benchmark_label != "없음" and results:
            bench_ticker = "^KS11" if "KS11" in benchmark_label else "SPY"
            bench_name = benchmark_label
            try:
                # 결과들의 합집합 기간으로 벤치마크 페치
                start_dt = min(r.equity_curve.index.min() for r in results if not r.equity_curve.empty)
                end_dt   = max(r.equity_curve.index.max() for r in results if not r.equity_curve.empty)
                from quant.data_loader import fetch_ohlcv
                bdf = fetch_ohlcv(
                    bench_ticker,
                    start=start_dt.strftime("%Y-%m-%d"),
                    end=end_dt.strftime("%Y-%m-%d"),
                )
                if bdf is not None and not bdf.empty:
                    px = bdf["Close"].dropna()
                    bench_curve = (px / px.iloc[0]) * float(initial_cash)
            except Exception as exc:
                st.warning(f"벤치마크 페치 실패: {exc}")

        st.session_state["bt_results"] = results
        st.session_state["bt_benchmark_curve"] = bench_curve
        st.session_state["bt_benchmark_name"]  = bench_name

    results = st.session_state.get("bt_results", [])
    bench_curve = st.session_state.get("bt_benchmark_curve")
    bench_name  = st.session_state.get("bt_benchmark_name", "")

    if not results:
        st.info("👆 전략을 선택하고 실행하세요.")
        return

    # ── 자산 곡선 비교 ──────────────────────────────────────────────────
    eq_fig = go.Figure()
    palette = ["#FFD700", "#00BFFF", "#FF69B4", "#26A69A", "#FFA500", "#FF6347", "#BA55D3"]
    for i, r in enumerate(results):
        if r.equity_curve.empty:
            continue
        eq_fig.add_trace(go.Scatter(
            x=r.equity_curve.index, y=r.equity_curve.values,
            mode="lines", name=r.strategy_name,
            line=dict(color=palette[i % len(palette)], width=1.5),
        ))
    if bench_curve is not None and not bench_curve.empty:
        eq_fig.add_trace(go.Scatter(
            x=bench_curve.index, y=bench_curve.values,
            mode="lines", name=f"벤치마크 — {bench_name}",
            line=dict(color="#CCCCCC", width=1.2, dash="dot"),
        ))
    _apply_dark_layout(
        eq_fig, height=460,
        xaxis_title="날짜", yaxis_title="자산",
        title=f"{ticker} · 전략별 자산 곡선",
    )
    st.plotly_chart(eq_fig, use_container_width=True)

    # ── 드로다운 비교 ───────────────────────────────────────────────────
    dd_fig = go.Figure()
    for i, r in enumerate(results):
        if r.drawdown.empty:
            continue
        dd_fig.add_trace(go.Scatter(
            x=r.drawdown.index, y=r.drawdown.values * 100,
            mode="lines", name=r.strategy_name,
            line=dict(color=palette[i % len(palette)], width=1.2),
            fill="tozeroy", fillcolor=_hex_to_rgba(palette[i % len(palette)], 0.2),
        ))
    _apply_dark_layout(
        dd_fig, height=320,
        xaxis_title="날짜", yaxis_title="드로다운 (%)",
        title="드로다운 비교",
    )
    st.plotly_chart(dd_fig, use_container_width=True)

    # ── 성과 지표 ────────────────────────────────────────────────────────
    st.markdown("##### 📊 성과 지표 비교")
    table = compare_strategies(results)
    fmt = {
        "total_return": "{:+.2%}", "cagr": "{:+.2%}", "volatility": "{:.2%}",
        "sharpe": "{:.3f}", "sortino": "{:.3f}", "calmar": "{:.3f}",
        "mdd": "{:.2%}", "win_rate": "{:.2%}", "profit_factor": "{:.2f}",
        "expectancy": "{:+.2%}", "best_day": "{:+.2%}", "worst_day": "{:+.2%}",
        "avg_bars_held": "{:.1f}",
    }
    styled = table.style.format({k: v for k, v in fmt.items() if k in table.columns})
    st.dataframe(styled, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# Tab 7 — 매크로
# ════════════════════════════════════════════════════════════════════════════
def render_macro_tab() -> None:
    st.subheader("🌍 글로벌 매크로 레짐 분석 (FRED)")

    # ── FRED API Key 안내 ──────────────────────────────────────────────
    with st.expander(
        "ℹ️ FRED API Key가 필요합니다 — 처음 사용 시 펼쳐서 설정 안내 보기",
        expanded=not bool(FRED_API_KEY),
    ):
        st.markdown(
            """
**FRED**(Federal Reserve Economic Data)는 미국 St. Louis 연준이 운영하는 **무료 경제 데이터** 서비스입니다.
이 탭은 아래 6대 매크로 시그널로 시장 레짐(RISK_ON / NEUTRAL / CAUTION / RISK_OFF)을 진단합니다:

- 미 국채 10y-2y 스프레드 (장단기 금리차)
- 하이일드 회사채 스프레드 (BAML HY OAS)
- ISM 제조업 PMI
- VIX (공포지수)
- DXY (달러 인덱스)
- CPI YoY (물가 상승률)

**무료 키 발급 — 1분 소요:**
1. https://fred.stlouisfed.org/docs/api/api_key.html 접속 → 회원가입(My Account)
2. **"Request API Key"** → 32자 키 복사

**키 등록** — 프로젝트 루트의 `.streamlit/secrets.toml` 파일에:
```toml
FRED_API_KEY = "여기에_본인_키_붙여넣기"
```
또는 OS 환경변수 `FRED_API_KEY=...` 후 Streamlit 재시작.
            """
        )
        if FRED_API_KEY:
            st.success(f"✅ FRED 키 인식됨 (마지막 4자리 …{FRED_API_KEY[-4:]})")
        else:
            st.warning("❌ FRED 키 미설정 — 위 안내대로 등록 후 페이지를 새로고침하세요.")

    period_years = st.slider("기간 (년)", 1, 10, 5, key="macro_years")

    if st.button(
        "🌐 FRED 데이터 페치 + 진단",
        type="primary",
        use_container_width=True,
        disabled=not bool(FRED_API_KEY),
    ):
        start = (datetime.today() - timedelta(days=365 * period_years)).strftime("%Y-%m-%d")
        with st.spinner("FRED 시계열 다운로드..."):
            try:
                # 키 인식 여부 먼저 확인
                from config.settings import FRED_API_KEY as _fkey
                if not _fkey:
                    st.error("FRED_API_KEY가 비어 있습니다. Streamlit을 재시작하세요.")
                    return
                # 단일 시리즈 테스트 (빠른 실패 확인)
                try:
                    from fredapi import Fred as _Fred
                    _test = _Fred(api_key=_fkey).get_series("DGS10", observation_start="2024-01-01")
                    if _test is None or len(_test) == 0:
                        raise ValueError("DGS10 테스트 시리즈가 비어 있습니다.")
                except Exception as _te:
                    st.error(f"FRED API 연결 실패: {_te}\n\n키: …{_fkey[-6:]} / 네트워크 또는 키 유효성 확인 필요")
                    return
                panel = fetch_macro_panel(start=start)
                if panel.empty:
                    st.error("FRED 패널 페치 실패 — 개별 시리즈가 모두 비었습니다. 로그를 확인하세요.")
                    return
                snap: MacroSnapshot = compute_regime(panel)
                st.session_state["macro_snap"] = snap
            except Exception as exc:
                st.error(f"매크로 분석 실패: {exc}")
                return

    snap: Optional[MacroSnapshot] = st.session_state.get("macro_snap")
    if snap is None:
        st.info("👆 위 버튼을 눌러 FRED 데이터를 가져오세요. (FRED_API_KEY 필요)")
        return

    # ── 레짐 카드 ────────────────────────────────────────────────────────
    regime_color = {
        "RISK_ON":  ("🟢", "위험선호"),
        "NEUTRAL":  ("🟡", "중립"),
        "CAUTION":  ("🟠", "경계"),
        "RISK_OFF": ("🔴", "위험회피"),
        "UNKNOWN":  ("⚪", "데이터부족"),
    }
    icon, kor = regime_color.get(snap.regime, ("⚪", ""))
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("현재 레짐",  f"{icon} {snap.regime}", delta=kor)
    col_b.metric("종합 점수",  f"{snap.score:.1f} / 100")
    col_c.metric("기준일",      str(snap.asof.date()) if snap.asof else "-")

    st.markdown("##### 🚦 6대 매크로 시그널")
    sig_rows = [{"지표": k, "진단": v} for k, v in snap.signals.items()]
    st.dataframe(pd.DataFrame(sig_rows), use_container_width=True, hide_index=True)

    # ── 자산배분 추천 ───────────────────────────────────────────────────
    st.markdown("##### 💼 레짐별 자산배분 추천")
    alloc = recommend_allocation(snap)
    pie = go.Figure(go.Pie(
        labels=list(alloc.keys()),
        values=list(alloc.values()),
        hole=0.45,
        marker=dict(colors=["#26A69A", "#00BFFF", "#FFD700", "#FF69B4"]),
    ))
    _apply_dark_layout(pie, height=360, showlegend=True)
    st.plotly_chart(pie, use_container_width=True)

    # ── 시계열 그래프 ───────────────────────────────────────────────────
    panel = snap.panel
    if not panel.empty:
        with st.expander("📈 매크로 시계열 차트"):
            chart_keys = ["yield_curve_2_10", "hy_spread", "vix",
                          "ism_manufacturing", "us_cpi_yoy", "dxy"]
            available = [k for k in chart_keys if k in panel.columns]
            if available:
                tabs = st.tabs(available)
                for tab, key in zip(tabs, available):
                    with tab:
                        ts_fig = go.Figure(go.Scatter(
                            x=panel.index, y=panel[key].values,
                            mode="lines", name=key, line=dict(color="#00BFFF"),
                        ))
                        _apply_dark_layout(ts_fig, height=320, title=key)
                        st.plotly_chart(ts_fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# Tab 8 — 스캐너
# ════════════════════════════════════════════════════════════════════════════
def render_scanner_tab() -> None:
    st.subheader("🔍 KOSPI / KOSDAQ 전종목 스캐너")
    st.caption("⚠️ KOSPI 전종목 스캔은 약 15분 소요. 테스트는 universe limit으로 줄여서 실행하세요.")

    # "느슨 테스트 프리셋" 버튼 — 슬라이더 키를 갱신하고 rerun
    if st.button("🟢 느슨한 테스트 프리셋 (limit 50, score 30, vol 1.3×)"):
        st.session_state["scan_limit"] = 50
        st.session_state["scan_minscore"] = 30
        st.session_state["scan_volratio"] = 1.3
        st.session_state["scan_min_value"] = 10
        st.rerun()

    col_a, col_b, col_c = st.columns(3)
    market = col_a.selectbox("시장", ["KOSPI", "KOSDAQ", "BOTH"])
    preset = col_b.selectbox(
        "프리셋",
        ["가치+추세+거래량 (3대 필터)", "모멘텀 돌파", "딥 밸류"],
    )
    limit = col_c.number_input(
        "유니버스 제한 (0=전체)", min_value=0, step=10,
        key="scan_limit",
        value=int(st.session_state.get("scan_limit", 100)),
    )

    st.caption(
        "ℹ️ '모멘텀 돌파' 프리셋은 거래량 비율 + 터틀 20/55일 돌파 + MACD 강세를 모두 통과해야 합니다. "
        "'가치+추세+거래량'은 추가로 종합점수·내재가치 저평가율 필터가 걸립니다."
    )

    col_d, col_e = st.columns(2)
    min_score = col_d.slider(
        "최소 종합점수", 0, 100,
        key="scan_minscore",
        value=int(st.session_state.get("scan_minscore", int(SCANNER_MIN_SCORE))),
    )
    min_vol_ratio = col_e.slider(
        "최소 거래량 비율 (×20일평균)", 1.0, 5.0, step=0.1,
        key="scan_volratio",
        value=float(st.session_state.get("scan_volratio", 1.5)),
    )

    min_value_disc = st.slider(
        "최소 저평가율 (%) — 가치/딥밸류 프리셋 한정",
        0, 50,
        key="scan_min_value",
        value=int(st.session_state.get("scan_min_value", 20)),
    )

    if st.button("🚀 스캔 시작", type="primary", use_container_width=True):
        progress = st.progress(0.0, text="유니버스 로딩 중...")
        info_box = st.empty()

        def _on_progress(done: int, total: int, ticker: str) -> None:
            try:
                progress.progress(done / total, text=f"스캔 {done}/{total}: {ticker}")
            except Exception:
                pass

        kwargs = dict(
            market=market,
            min_score=min_score,
            limit=limit if limit > 0 else None,
            progress_callback=_on_progress,
        )

        with st.spinner("스캔 실행 중..."):
            try:
                if "가치" in preset:
                    result = scan_value_trend_volume(
                        min_value_discount=min_value_disc,
                        min_volume_ratio=min_vol_ratio,
                        **kwargs,
                    )
                elif "모멘텀" in preset:
                    result = scan_momentum_breakout(
                        min_volume_ratio=min_vol_ratio,
                        **kwargs,
                    )
                else:
                    result = scan_deep_value(min_value_discount=min_value_disc, **kwargs)
            except Exception as exc:
                st.error(f"스캔 실패: {exc}")
                return
        progress.empty()
        info_box.empty()
        st.session_state["scan_result"] = result

    result: Optional[ScanResult] = st.session_state.get("scan_result")
    if result is None:
        st.info("👆 시장과 프리셋을 선택하고 스캔을 시작하세요.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("스캔 종목수",  result.n_scanned)
    col2.metric("필터 통과",    result.n_passed)
    col3.metric("실패",         result.n_failed)
    col4.metric("소요 시간",    f"{result.elapsed_sec:.1f}초")

    # ── 통과 종목 표 ────────────────────────────────────────────────────
    df = result.to_dataframe(only_passed=True)
    if df.empty:
        st.warning("필터를 통과한 종목이 없습니다.")
        st.info(
            f"**현재 조건**: limit={limit}, min_score={min_score}, "
            f"거래량≥{min_vol_ratio:.1f}× 평균, 저평가율≥{min_value_disc}%\n\n"
            f"**완화 추천** — universe limit을 100+ 로 늘리고, min_score를 30대, "
            f"거래량 비율을 1.3-1.5×, 저평가율을 10% 정도로 조정해 보세요. "
            f"또는 위의 🟢 '느슨한 테스트 프리셋' 버튼을 누른 뒤 다시 스캔."
        )
    else:
        cols_show = [
            "ticker", "name", "last_price", "vol_ratio_20d", "pct_change_1d",
            "pct_change_20d", "overall_score", "signal", "ma_phase_name",
            "macd_state", "ichimoku_state", "turtle_20d", "turtle_55d",
            "intrinsic_discount_pct", "has_bullish_pattern",
        ]
        cols_show = [c for c in cols_show if c in df.columns]
        st.markdown(f"##### 🏆 상위 종목 (점수 순) — 총 {len(df)}개")
        st.dataframe(df[cols_show], use_container_width=True, hide_index=True)

    if result.failed:
        with st.expander(f"❌ 실패 종목 ({len(result.failed)}개)"):
            err_df = pd.DataFrame([
                {"ticker": r.ticker, "name": r.name, "error": r.error}
                for r in result.failed
            ])
            st.dataframe(err_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# 메인 진입점
# ════════════════════════════════════════════════════════════════════════════
def _render_top_summary(result: AnalysisResult) -> None:
    """상단 종합 카드 — 모든 탭에서 공통 노출."""
    sig_icon = SIGNAL_ICONS.get(result.signal, "⬜")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("종합 점수",  f"{result.overall_score:.1f} / 100")
    col2.metric("신호",       f"{sig_icon} {result.signal}")
    col3.metric("이평 국면",  f"국면 {result.ma_phase} — {_ma_phase_name(result.ma_phase)}")
    col4.metric("MACD",       result.triple_macd.get("consensus", "-"))
    col5.metric("일목",       result.ichimoku.get("breakout", "-"))


def main() -> None:
    """Streamlit 메인 — pages/01_Quant_Dashboard.py 가 호출."""
    st.set_page_config(
        page_title="Ultimate Quant Dashboard",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Ultimate Quant Dashboard")
    st.caption(
        "Phase 1~5 통합 — 기술분석 · ML 앙상블 · 평균분산 최적화 · 백테스트 · 매크로 레짐 · 전종목 스캐너"
    )

    # ── 사이드바 ─────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ 분석 설정")

        ticker_input = st.text_input(
            "티커 또는 종목명",
            value="NVDA",
            help="예: NVDA, 005930.KS, 005930, '삼성전자', 'SK하이닉스', '알루코'",
            key="sidebar_ticker_input",
        )

        # 한글/영문/티커 → 정규 티커 변환
        ticker = (ticker_input or "").strip()
        try:
            resolved = resolve_ticker(ticker_input)
            if resolved.upper() != ticker_input.strip().upper():
                nm = lookup_name(resolved)
                st.caption(f"→ 해석: `{resolved}`" + (f"  ({nm})" if nm else ""))
            ticker = resolved
        except AmbiguousTickerError as exc:
            options = [f"{n}  ({t})" for n, t in exc.candidates]
            picked = st.selectbox("후보를 선택하세요", options, key="sidebar_ticker_pick")
            ticker = picked.rsplit("(", 1)[1].rstrip(") ").strip()
        except ValueError as exc:
            st.warning(str(exc))


        period_label = st.selectbox("조회 기간", ["1년", "2년", "3년", "5년"], index=1)
        period_days = {"1년": 365, "2년": 730, "3년": 1095, "5년": 1825}[period_label]

        swing_order = st.slider(
            "스윙 감도 (order)",
            min_value=2, max_value=15, value=5,
            help=(
                "argrelextrema의 order 파라미터. N이면 **좌우 N봉을 모두 능가**하는 봉만 "
                "스윙고/저점으로 판정합니다. 작을수록 잡음↑ 단기 스윙, 클수록 굵직한 변곡점만 잡힘."
            ),
        )
        run_btn = st.button("🔍 단일종목 분석 실행", use_container_width=True, type="primary")

        st.divider()
        st.caption(f"📅 오늘: {datetime.today().strftime('%Y-%m-%d')}")
        st.caption(f"💰 무위험수익률: {RISK_FREE_RATE:.1%}")
        st.caption(f"🎯 목표 변동성: {TARGET_VOLATILITY:.1%}")
        st.caption("ℹ️ 자금관리·포지션사이징은 '💼 내 포트폴리오' 탭의 현금+평가금액을 사용합니다.")

    # ── 단일종목 분석 트리거 ────────────────────────────────────────────
    if run_btn:
        end_date   = datetime.today().strftime("%Y-%m-%d")
        start_date = (datetime.today() - timedelta(days=period_days)).strftime("%Y-%m-%d")

        with st.spinner(f"{ticker} OHLCV 페치..."):
            df = None
            try:
                df = fetch_ohlcv(ticker, start=start_date, end=end_date)
            except Exception as exc:
                # KOSDAQ(.KQ)이 실패하면 KOSPI(.KS)로 폴백 시도
                if ticker.endswith(".KQ"):
                    try:
                        alt = ticker[:-3] + ".KS"
                        df = fetch_ohlcv(alt, start=start_date, end=end_date)
                        st.info(f"`{ticker}` 실패 → `{alt}` 로 폴백 성공")
                        ticker = alt
                    except Exception as exc2:
                        st.error(f"데이터 로드 실패: {exc2}")
                        st.stop()
                else:
                    st.error(f"데이터 로드 실패: {exc}")
                    st.stop()
            if df is None or len(df) < 30:
                st.error(f"OHLCV 데이터 부족 ({len(df) if df is not None else 0}봉). 다른 종목을 시도하세요.")
                st.stop()
        with st.spinner("기술적 분석..."):
            total_assets = _compute_total_assets(ticker)
            result = analyze(ticker, df, total_assets=total_assets, swing_order=swing_order)
        st.session_state["quant_result"] = result
        st.session_state["quant_ticker"] = ticker
        # 새 분석 시 ML/백테스트 결과 무효화
        st.session_state.pop("ml_model", None)
        st.session_state.pop("bt_results", None)

    # ── 8탭 레이아웃 (스캐너는 '포트폴리오 최적화' 탭으로 통합) ─────────
    tabs = st.tabs([
        "📈 차트분석", "🐢 터틀신호", "💰 자금관리",
        "🤖 ML예측", "💼 내 포트폴리오", "📦 포트폴리오 최적화",
        "🔄 백테스트", "🌍 매크로",
    ])

    result: Optional[AnalysisResult] = st.session_state.get("quant_result")
    cur_ticker = st.session_state.get("quant_ticker", "")

    with tabs[0]:
        if result is None:
            st.info("👈 사이드바에서 단일종목 분석을 먼저 실행하세요.")
        else:
            _render_top_summary(result)
            st.divider()
            render_chart_tab(result)

    with tabs[1]:
        if result is None:
            st.info("👈 단일종목 분석 필요")
        else:
            _render_top_summary(result)
            st.divider()
            render_turtle_tab(result)

    with tabs[2]:
        if result is None:
            st.info("👈 단일종목 분석 필요")
        else:
            _render_top_summary(result)
            st.divider()
            render_risk_tab(result)

    with tabs[3]:
        if result is None:
            st.info("👈 단일종목 분석 필요")
        else:
            render_ml_tab(cur_ticker, result.df)

    with tabs[4]:
        render_my_portfolio_tab()  # 사용자 보유 포트폴리오

    with tabs[5]:
        render_portfolio_tab()  # 평균-분산 최적화

    with tabs[6]:
        if result is None:
            st.info("👈 단일종목 분석 필요")
        else:
            render_backtest_tab(cur_ticker, result.df)

    with tabs[7]:
        render_macro_tab()  # 단일종목 무관


if __name__ == "__main__":
    main()
