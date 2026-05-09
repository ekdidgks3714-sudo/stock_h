"""
포트폴리오 차트 레이어 — yfinance + Plotly.
Streamlit에 직접 의존하지 않으며 Figure 객체와 가격 데이터만 반환한다.
"""

import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from plotly.subplots import make_subplots

DEFAULT_WATCHLIST: list[dict] = [
    {"name": "우리기술투자", "ticker": "041190.KQ", "buy_price": 8020.0},
    {"name": "NFLX",        "ticker": "NFLX",       "buy_price": 0.0},
    {"name": "ALAB",        "ticker": "ALAB",       "buy_price": 0.0},
    {"name": "SMR",         "ticker": "SMR",        "buy_price": 0.0},
]

# 하위 호환용 (market_data.py 등에서 참조)
WATCHLIST = {row["name"]: row["ticker"] for row in DEFAULT_WATCHLIST}

_DARK_BG    = "#1A1A2E"
_DARK_PAPER = "#16213E"
_TEAL       = "#4ECDC4"
_SALMON     = "#F38181"
_GOLD       = "#FFD700"
_TEXT       = "#E0E0E0"


# ── 데이터 수집 ──────────────────────────────────────────────────────

def fetch_ohlcv(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """yfinance OHLCV 반환. 데이터가 비어 있으면 ValueError."""
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"'{ticker}' 데이터를 불러올 수 없습니다. 티커를 확인하세요.")
    # MultiIndex 컬럼 제거 (single ticker 시 발생)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df


def fetch_current_price(ticker: str) -> float | None:
    """현재가(또는 최신 종가)를 float으로 반환. 실패 시 None."""
    try:
        info = yf.Ticker(ticker).fast_info
        price = getattr(info, "last_price", None) or getattr(info, "regularMarketPrice", None)
        return float(price) if price else None
    except Exception:
        return None


def fetch_price_change(ticker: str) -> dict:
    """
    1일 / 1주 수익률(%)을 계산하여 반환.
    반환: {"current": float, "change_1d": float, "change_1w": float}
    """
    try:
        df = yf.download(ticker, period="10d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if df.empty or len(df) < 2:
            return {}
        close = df["Close"]
        current = float(close.iloc[-1])
        change_1d = (current / float(close.iloc[-2]) - 1) * 100 if len(close) >= 2 else 0.0
        change_1w = (current / float(close.iloc[0]) - 1) * 100
        return {"current": current, "change_1d": change_1d, "change_1w": change_1w}
    except Exception:
        return {}


# ── 지표 계산 ────────────────────────────────────────────────────────

def calc_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """EMA 기반 MACD 계산. (macd_line, signal_line, histogram) 반환."""
    ema_fast   = close.ewm(span=fast,   adjust=False).mean()
    ema_slow   = close.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


# ── 차트 빌더 ────────────────────────────────────────────────────────

def build_chart(
    df: pd.DataFrame,
    ticker: str,
    buy_price: float | None = None,
) -> go.Figure:
    """
    3-row subplot Figure 반환:
      Row 1 (60%): 캔들스틱 + (optional) 매수단가 수평선 + 수익률 annotation
      Row 2 (25%): MACD line / signal line / histogram
      Row 3 (15%): Volume 막대 (양봉=틸, 음봉=살몬)
    """
    close = df["Close"].squeeze()
    macd_line, signal_line, histogram = calc_macd(close)

    # 볼륨 색상: 종가 >= 시가 → 양봉(틸), 그 외 → 음봉(살몬)
    vol_colors = [
        _TEAL if float(c) >= float(o) else _SALMON
        for c, o in zip(df["Close"].squeeze(), df["Open"].squeeze())
    ]

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.60, 0.25, 0.15],
        subplot_titles=[ticker, "MACD", "Volume"],
    )

    # ── Row 1: 캔들스틱
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"].squeeze(),
            high=df["High"].squeeze(),
            low=df["Low"].squeeze(),
            close=close,
            increasing_line_color=_TEAL,
            decreasing_line_color=_SALMON,
            name=ticker,
            showlegend=False,
        ),
        row=1, col=1,
    )

    # 매수단가 수평선
    if buy_price is not None and buy_price > 0:
        current_price = float(close.iloc[-1])
        ret_pct = (current_price / buy_price - 1) * 100
        color   = _TEAL if ret_pct >= 0 else _SALMON
        sign    = "+" if ret_pct >= 0 else ""

        fig.add_hline(
            y=buy_price,
            line_dash="dash",
            line_color=_GOLD,
            line_width=1.5,
            annotation_text=f"매수단가 {buy_price:,.0f}  ({sign}{ret_pct:.1f}%)",
            annotation_font_color=_GOLD,
            annotation_position="top left",
            row=1, col=1,
        )

    # ── Row 2: MACD
    hist_colors = [_TEAL if v >= 0 else _SALMON for v in histogram]
    fig.add_trace(
        go.Bar(x=df.index, y=histogram, marker_color=hist_colors,
               name="Histogram", showlegend=False, opacity=0.6),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=macd_line, line=dict(color=_TEAL, width=1.5),
                   name="MACD", showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=signal_line, line=dict(color=_SALMON, width=1.5),
                   name="Signal", showlegend=False),
        row=2, col=1,
    )

    # ── Row 3: Volume
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"].squeeze(),
               marker_color=vol_colors, name="Volume", showlegend=False),
        row=3, col=1,
    )

    # ── 레이아웃
    fig.update_layout(
        paper_bgcolor=_DARK_PAPER,
        plot_bgcolor=_DARK_BG,
        font=dict(color=_TEXT, family="Noto Sans KR, sans-serif"),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        height=700,
    )
    for i in range(1, 4):
        fig.update_xaxes(
            gridcolor="#2A2A4A", showgrid=True, row=i, col=1,
            rangebreaks=[dict(bounds=["sat", "mon"])],  # 주말 제거
        )
        fig.update_yaxes(
            gridcolor="#2A2A4A", showgrid=True, row=i, col=1,
        )

    return fig
