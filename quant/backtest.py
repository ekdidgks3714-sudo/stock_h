"""
Backtesting Engine — Phase 3

목표
-----
시그널 시계열(또는 진입/청산 boolean 시리즈)을 받아 슬리피지/수수료 포함의
정확한 손익을 산출하고, 월스트리트 표준 성과지표(Sharpe / Sortino / Calmar /
MDD / Win Rate / Profit Factor / Expectancy 등)를 한 번에 반환한다.

vectorbt가 설치되어 있으면 그것을 사용하되, 폴백으로 순수 numpy/pandas
구현을 둔다 (의존성 없이도 백테스트가 가능하도록).

핵심 가정
----------
- **Look-ahead bias 차단**: 모든 매매 결정은 t 종가 시점이지만 체결은 t+1 시가
  (또는 t+1 종가) 가정. 사용자가 `shift_signals=True`로 자동 보정 가능.
- **거래비용**: 진입+청산 각각 commission + slippage 적용 → 왕복 0.3% 기본.
- **포지션 사이즈**: 1) 전액 투입 / 2) 고정 비율 / 3) ATR 기반 unit sizing.
- **공매도**: short 포지션도 지원하나, 한국시장 사용자가 주 대상이므로 기본 long-only.

지원 전략 패턴
---------------
- `run_signal_backtest`: entries/exits boolean 시리즈 (가장 일반적)
- `run_signal_strength_backtest`: -1~+1 연속 시그널 (ML 확률 기반)
- `run_turtle_backtest`: 20일/55일 돌파 룰 자동 적용
- `run_ma_crossover_backtest`: 단순 골든/데드 크로스
- `run_rebalance_backtest`: 다중자산 정기 리밸런스

모든 백테스트는 동일 형식의 `BacktestResult`를 반환해 UI에서 통일된 시각화 가능.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Union

import numpy as np
import pandas as pd

try:
    import vectorbt as vbt
    _HAS_VBT = True
except ImportError:
    _HAS_VBT = False

from config.settings import (
    BACKTEST_INITIAL_CASH,
    BACKTEST_COMMISSION,
    BACKTEST_SLIPPAGE,
    RISK_FREE_RATE,
    ATR_PERIOD,
    ATR_STOP_MULTIPLIER,
    RISK_PCT_PER_TRADE,
)

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# ════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class Trade:
    """단일 매매 기록 (왕복)."""
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    direction: str          # 'long' | 'short'
    pnl: float              # 절대 손익 (수수료 차감)
    pnl_pct: float          # 수익률 (수수료 차감)
    bars_held: int


@dataclass
class BacktestResult:
    """백테스트 통합 결과 — UI/리포트에서 그대로 사용."""

    equity_curve: pd.Series       # 자산 곡선 (시작값 = initial_cash)
    returns: pd.Series            # 일별 수익률
    drawdown: pd.Series           # 누적 드로다운 (음수)
    positions: pd.Series          # 일별 포지션 (1=long, 0=cash, -1=short)
    trades: List[Trade]           # 왕복 거래 리스트

    # 핵심 지표
    metrics: Dict[str, float] = field(default_factory=dict)

    # 메타
    initial_cash: float = BACKTEST_INITIAL_CASH
    commission: float   = BACKTEST_COMMISSION
    slippage: float     = BACKTEST_SLIPPAGE
    strategy_name: str  = ""

    @property
    def final_equity(self) -> float:
        return float(self.equity_curve.iloc[-1])

    @property
    def total_return(self) -> float:
        return float(self.equity_curve.iloc[-1] / self.initial_cash - 1.0)


# ════════════════════════════════════════════════════════════════════════════
# 성과 지표 계산
# ════════════════════════════════════════════════════════════════════════════
def compute_metrics(
    equity_curve: pd.Series,
    trades: List[Trade],
    risk_free: float = RISK_FREE_RATE,
) -> Dict[str, float]:
    """
    표준 백테스트 성과 지표 — 헤지펀드 듀딜리전스에서 묻는 모든 항목.
    """
    if equity_curve.empty:
        return {}

    rets = equity_curve.pct_change().dropna()
    n = len(rets)
    if n == 0:
        return {}

    # ── 수익성 ─────────────────────────────────────────────────────────
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)
    cagr = float(equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (TRADING_DAYS / n) - 1.0
    annual_vol = float(rets.std() * np.sqrt(TRADING_DAYS))

    # Sharpe (연환산)
    excess = rets - risk_free / TRADING_DAYS
    sharpe = float(excess.mean() / rets.std() * np.sqrt(TRADING_DAYS)) if rets.std() > 0 else 0.0

    # Sortino — 하방 변동성만 분모로
    downside = rets[rets < 0]
    downside_vol = float(downside.std() * np.sqrt(TRADING_DAYS)) if len(downside) > 0 else 0.0
    sortino = float((rets.mean() - risk_free / TRADING_DAYS) / downside.std() * np.sqrt(TRADING_DAYS)) \
              if len(downside) > 0 and downside.std() > 0 else 0.0

    # ── MDD ──────────────────────────────────────────────────────────────
    rolling_max = equity_curve.cummax()
    drawdown = equity_curve / rolling_max - 1.0
    mdd = float(drawdown.min())

    # MDD duration (저점 → 회복까지의 최대 일수)
    is_dd = drawdown < 0
    mdd_duration = 0
    if is_dd.any():
        # 새 고점 갱신 그룹별로 길이 측정
        groups = (is_dd != is_dd.shift()).cumsum()
        for _, g in is_dd.groupby(groups):
            if g.iloc[0]:
                mdd_duration = max(mdd_duration, len(g))

    # Calmar = CAGR / |MDD|
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0

    # ── 트레이드 통계 ────────────────────────────────────────────────────
    n_trades = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    win_rate = float(len(wins) / n_trades) if n_trades > 0 else 0.0

    avg_win  = float(np.mean([t.pnl_pct for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl_pct for t in losses])) if losses else 0.0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss  # per-trade 기대값(%)

    gross_profit = float(sum(t.pnl for t in wins))
    gross_loss   = float(abs(sum(t.pnl for t in losses)))
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else float("inf")

    avg_bars = float(np.mean([t.bars_held for t in trades])) if trades else 0.0

    # ── 일별 통계 ────────────────────────────────────────────────────────
    daily_win_rate = float((rets > 0).sum() / n)
    best_day  = float(rets.max())
    worst_day = float(rets.min())

    return {
        "total_return":  total_return,
        "cagr":          cagr,
        "volatility":    annual_vol,
        "sharpe":        sharpe,
        "sortino":       sortino,
        "calmar":        calmar,
        "mdd":           mdd,
        "mdd_duration":  int(mdd_duration),
        "n_trades":      int(n_trades),
        "win_rate":      win_rate,
        "avg_win_pct":   avg_win,
        "avg_loss_pct":  avg_loss,
        "expectancy":    expectancy,
        "profit_factor": profit_factor,
        "avg_bars_held": avg_bars,
        "daily_win_rate": daily_win_rate,
        "best_day":      best_day,
        "worst_day":     worst_day,
        "n_days":        int(n),
    }


# ════════════════════════════════════════════════════════════════════════════
# 핵심 백테스트 엔진 (단일 자산, 폴백 구현)
# ════════════════════════════════════════════════════════════════════════════
def _execute_signal_backtest(
    df: pd.DataFrame,
    entries: pd.Series,
    exits: pd.Series,
    initial_cash: float,
    commission: float,
    slippage: float,
    shift_signals: bool,
    direction: str = "long",
    size_fraction: float = 1.0,
    strategy_name: str = "",
) -> BacktestResult:
    """
    Boolean 시그널 → 체결 → equity curve 시뮬레이션.

    체결 모델:
      - 시그널 발생일 t의 종가 기준으로 결정
      - 다음 영업일(t+1) 시가에 체결 (shift_signals=True 시)
      - 체결가 = exec_price × (1 + slippage)  [매수]
                exec_price × (1 - slippage)  [매도]
      - 수수료 = 거래대금 × commission (양방 부과)
    """
    df = df.copy()
    close = df["Close"].astype(float)
    open_  = df["Open"].astype(float)

    # 시그널 시점을 다음 봉으로 이동 (look-ahead 방지)
    if shift_signals:
        entries = entries.astype(bool).shift(1, fill_value=False)
        exits   = exits.astype(bool).shift(1,   fill_value=False)
        exec_price = open_   # 다음 봉 시가 체결
    else:
        exec_price = close   # 종가 체결 (테스트/디버그 용)

    # 인덱스 정렬
    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits   = exits.reindex(df.index,   fill_value=False).astype(bool)

    cash = float(initial_cash)
    shares = 0.0
    avg_entry_price = 0.0
    entry_date = None
    entry_bar  = 0

    equity_list: List[float] = []
    position_list: List[int] = []
    trades: List[Trade] = []

    sign = 1 if direction == "long" else -1

    for i, dt in enumerate(df.index):
        px = float(exec_price.iloc[i])
        cl = float(close.iloc[i])

        # 1) 청산 먼저 처리 (동시 시그널 안전)
        if shares != 0 and exits.iloc[i]:
            if direction == "long":
                exit_px = px * (1 - slippage)
                proceeds = shares * exit_px * (1 - commission)
                pnl = proceeds - shares * avg_entry_price * (1 + commission)
            else:  # short: 매도가 진입, 매수가 청산
                exit_px = px * (1 + slippage)
                # short pnl = (entry - exit) * shares; 차입수수료 무시
                cost = shares * exit_px * (1 + commission)
                proceeds = shares * avg_entry_price * (1 - commission) - (cost - shares * avg_entry_price)
                pnl = (avg_entry_price - exit_px) * shares - \
                      shares * exit_px * commission - shares * avg_entry_price * commission
                proceeds = cash + pnl  # short은 cash가 변동
            cash = proceeds if direction == "long" else cash + pnl
            pnl_pct = pnl / (avg_entry_price * shares) if avg_entry_price * shares > 0 else 0.0
            trades.append(Trade(
                entry_date=entry_date,
                exit_date=dt,
                entry_price=avg_entry_price,
                exit_price=exit_px,
                shares=shares,
                direction=direction,
                pnl=pnl,
                pnl_pct=pnl_pct,
                bars_held=i - entry_bar,
            ))
            shares = 0.0
            avg_entry_price = 0.0
            entry_date = None

        # 2) 진입 (청산 후라야 새 진입 가능)
        if shares == 0 and entries.iloc[i]:
            invest = cash * size_fraction
            entry_px = px * (1 + slippage) if direction == "long" else px * (1 - slippage)
            cost_per_share = entry_px * (1 + commission)
            shares_to_buy = float(invest // cost_per_share) if direction == "long" else float(invest // entry_px)
            if shares_to_buy > 0:
                if direction == "long":
                    cash -= shares_to_buy * entry_px * (1 + commission)
                else:
                    cash += shares_to_buy * entry_px * (1 - commission)  # 공매도 대금 수령
                shares = shares_to_buy
                avg_entry_price = entry_px
                entry_date = dt
                entry_bar = i

        # 3) 일별 자산 평가
        if shares > 0:
            mark_to_market = cash + sign * shares * cl
            if direction == "short":
                # short equity = cash - shares * cl (현재 환매수 비용)
                mark_to_market = cash - shares * cl + shares * avg_entry_price
            equity_list.append(mark_to_market)
            position_list.append(sign)
        else:
            equity_list.append(cash)
            position_list.append(0)

    # 4) 마지막 보유 청산 (강제 평가)
    if shares > 0:
        last_px = float(close.iloc[-1])
        if direction == "long":
            proceeds = shares * last_px * (1 - slippage) * (1 - commission)
            pnl = proceeds - shares * avg_entry_price * (1 + commission)
            cash = proceeds
        else:
            exit_px = last_px * (1 + slippage)
            pnl = (avg_entry_price - exit_px) * shares
        pnl_pct = pnl / (avg_entry_price * shares) if avg_entry_price * shares > 0 else 0.0
        trades.append(Trade(
            entry_date=entry_date,
            exit_date=df.index[-1],
            entry_price=avg_entry_price,
            exit_price=last_px,
            shares=shares,
            direction=direction,
            pnl=pnl,
            pnl_pct=pnl_pct,
            bars_held=len(df) - 1 - entry_bar,
        ))
        # 마지막 equity는 강제청산 후로 보정
        equity_list[-1] = cash

    equity_curve = pd.Series(equity_list, index=df.index, name="equity")
    positions   = pd.Series(position_list, index=df.index, name="position")
    rets        = equity_curve.pct_change().fillna(0.0)
    rolling_max = equity_curve.cummax()
    drawdown    = equity_curve / rolling_max - 1.0

    metrics = compute_metrics(equity_curve, trades)

    return BacktestResult(
        equity_curve=equity_curve,
        returns=rets,
        drawdown=drawdown,
        positions=positions,
        trades=trades,
        metrics=metrics,
        initial_cash=initial_cash,
        commission=commission,
        slippage=slippage,
        strategy_name=strategy_name,
    )


# ════════════════════════════════════════════════════════════════════════════
# Public API — 전략별 래퍼
# ════════════════════════════════════════════════════════════════════════════
def run_signal_backtest(
    df: pd.DataFrame,
    entries: pd.Series,
    exits: pd.Series,
    initial_cash: float = BACKTEST_INITIAL_CASH,
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
    shift_signals: bool = True,
    direction: str = "long",
    size_fraction: float = 1.0,
    strategy_name: str = "Signal",
) -> BacktestResult:
    """범용 시그널 백테스트 — entries/exits boolean 시리즈."""
    return _execute_signal_backtest(
        df, entries, exits, initial_cash, commission, slippage,
        shift_signals, direction, size_fraction, strategy_name,
    )


def run_signal_strength_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    entry_threshold: float = 0.65,
    exit_threshold: float = 0.45,
    **kwargs,
) -> BacktestResult:
    """
    연속 시그널(예: ML 확률, RSI, MACD) → 임계값 기반 entries/exits 변환 후 백테스트.

    매수 조건: signal[t] >= entry_threshold
    매도 조건: signal[t] <= exit_threshold
    """
    signal = signal.reindex(df.index).ffill().fillna(0.5)
    entries = signal >= entry_threshold
    exits   = signal <= exit_threshold
    kwargs.setdefault("strategy_name", f"Strength({entry_threshold}/{exit_threshold})")
    return run_signal_backtest(df, entries, exits, **kwargs)


def run_turtle_backtest(
    df: pd.DataFrame,
    entry_window: int = 20,
    exit_window: int = 10,
    use_55d_filter: bool = False,
    **kwargs,
) -> BacktestResult:
    """
    터틀 트레이딩 룰 — N일 고가 경신 진입, M일 저가 이탈 청산.

    entry_window=20, exit_window=10  → 단기 시스템 (S1)
    entry_window=55, exit_window=20  → 장기 시스템 (S2)
    use_55d_filter=True              → 55일 추세 필터 추가 (직전 4×N 사이클 필터)
    """
    high = df["High"]
    low  = df["Low"]
    close = df["Close"]

    # 직전 봉까지의 N일 고저점 (look-ahead 방지)
    n_high = high.rolling(entry_window).max().shift(1)
    m_low  = low.rolling(exit_window).min().shift(1)

    entries = close > n_high
    exits   = close < m_low

    if use_55d_filter:
        # 추세 필터: 종가 > 55일 SMA 일 때만 진입
        sma55 = close.rolling(55).mean()
        entries = entries & (close > sma55)

    kwargs.setdefault("strategy_name", f"Turtle({entry_window}/{exit_window})")
    return run_signal_backtest(df, entries, exits, **kwargs)


def run_ma_crossover_backtest(
    df: pd.DataFrame,
    fast: int = 20,
    slow: int = 60,
    **kwargs,
) -> BacktestResult:
    """단순 MA 크로스오버 — 골든/데드 크로스."""
    close = df["Close"]
    ma_fast = close.rolling(fast).mean()
    ma_slow = close.rolling(slow).mean()
    cross_up   = (ma_fast > ma_slow) & (ma_fast.shift(1) <= ma_slow.shift(1))
    cross_down = (ma_fast < ma_slow) & (ma_fast.shift(1) >= ma_slow.shift(1))
    kwargs.setdefault("strategy_name", f"MA_X({fast}/{slow})")
    return run_signal_backtest(df, cross_up, cross_down, **kwargs)


def run_atr_breakout_backtest(
    df: pd.DataFrame,
    breakout_window: int = 20,
    atr_period: int = ATR_PERIOD,
    atr_stop_mult: float = ATR_STOP_MULTIPLIER,
    **kwargs,
) -> BacktestResult:
    """
    ATR 기반 변동성 돌파 + N×ATR 트레일링 스톱.

    진입: 종가 > N일 고가 갱신
    청산: 종가 < (최고가 - mult × ATR)  ← 트레일링 스톱
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/atr_period, adjust=False).mean()

    # 돌파 진입
    entry_thresh = high.rolling(breakout_window).max().shift(1)
    entries = close > entry_thresh

    # 트레일링 스톱: 진입 후 누적 최고가에서 mult×ATR 하락
    # 시그널 라인 사후계산이므로 매 시점의 잠재 stop_line 정의:
    rolling_peak = close.rolling(breakout_window, min_periods=1).max()
    stop_line = rolling_peak - atr_stop_mult * atr
    exits = close < stop_line

    kwargs.setdefault(
        "strategy_name",
        f"ATR_Breakout({breakout_window}d/{atr_stop_mult}xATR)",
    )
    return run_signal_backtest(df, entries, exits, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# 다중자산 리밸런스 백테스트
# ════════════════════════════════════════════════════════════════════════════
def run_rebalance_backtest(
    prices: pd.DataFrame,
    weights: pd.Series,
    initial_cash: float = BACKTEST_INITIAL_CASH,
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
    rebalance: str = "ME",
    strategy_name: str = "Rebalance",
) -> BacktestResult:
    """
    다중자산 정기 리밸런스 백테스트.

    Args:
        prices: DataFrame of asset prices (columns=tickers)
        weights: 목표 가중치 Series (sum=1)
        rebalance: 'D' / 'W' / 'ME' / 'QE' / 'YE'
    """
    prices = prices.replace([np.inf, -np.inf], np.nan).ffill().dropna(how="any")
    if prices.empty:
        raise ValueError("run_rebalance_backtest: empty prices")

    weights = weights.reindex(prices.columns).fillna(0.0)
    weights = weights / weights.sum() if weights.sum() > 0 else weights

    rb_dates = set(prices.resample(rebalance).first().index)

    cash = float(initial_cash)
    shares = pd.Series(0.0, index=prices.columns)
    equity_list = []
    trades: List[Trade] = []

    for i, (dt, row) in enumerate(prices.iterrows()):
        equity = cash + float((shares * row).sum())

        if dt in rb_dates or i == 0:
            # 리밸런스: 현재 보유를 모두 청산 후 재배분 (수수료 차감)
            target_value = equity * weights
            for ticker in prices.columns:
                px = float(row[ticker])
                if px <= 0 or np.isnan(px):
                    continue
                target_shares = target_value[ticker] / (px * (1 + slippage) * (1 + commission))
                delta = target_shares - shares[ticker]
                if abs(delta) * px < 1e-3:
                    continue
                if delta > 0:  # 매수
                    cost = delta * px * (1 + slippage) * (1 + commission)
                    cash -= cost
                else:           # 매도
                    proceeds = (-delta) * px * (1 - slippage) * (1 - commission)
                    cash += proceeds
                shares[ticker] = target_shares

        equity_list.append(cash + float((shares * row).sum()))

    equity_curve = pd.Series(equity_list, index=prices.index, name="equity")
    rets = equity_curve.pct_change().fillna(0.0)
    rolling_max = equity_curve.cummax()
    drawdown = equity_curve / rolling_max - 1.0
    positions = pd.Series(1, index=prices.index, name="position")

    metrics = compute_metrics(equity_curve, trades)

    return BacktestResult(
        equity_curve=equity_curve,
        returns=rets,
        drawdown=drawdown,
        positions=positions,
        trades=trades,
        metrics=metrics,
        initial_cash=initial_cash,
        commission=commission,
        slippage=slippage,
        strategy_name=strategy_name,
    )


# ════════════════════════════════════════════════════════════════════════════
# Buy & Hold 벤치마크
# ════════════════════════════════════════════════════════════════════════════
def run_buy_hold(
    df: pd.DataFrame,
    initial_cash: float = BACKTEST_INITIAL_CASH,
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
) -> BacktestResult:
    """Buy & Hold — 모든 전략 비교의 baseline."""
    close = df["Close"]
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits   = pd.Series(False, index=df.index)
    if n > 1:
        entries.iloc[0] = True
        exits.iloc[-1]  = True
    return _execute_signal_backtest(
        df, entries, exits,
        initial_cash=initial_cash,
        commission=commission,
        slippage=slippage,
        shift_signals=False,   # 첫 봉에 즉시 매수
        direction="long",
        size_fraction=1.0,
        strategy_name="BuyHold",
    )


# ════════════════════════════════════════════════════════════════════════════
# 전략 비교 유틸
# ════════════════════════════════════════════════════════════════════════════
def _empty_backtest_result(name: str, initial_cash: float, msg: str = "") -> BacktestResult:
    """가격이 부족하거나 가중치가 비었을 때 안전한 빈 결과 반환."""
    idx = pd.DatetimeIndex([])
    return BacktestResult(
        equity_curve=pd.Series(dtype=float, index=idx),
        returns=pd.Series(dtype=float, index=idx),
        drawdown=pd.Series(dtype=float, index=idx),
        positions=pd.Series(dtype=int, index=idx),
        trades=[],
        metrics={"error": 1.0, "msg": msg} if msg else {},
        initial_cash=initial_cash,
        strategy_name=name,
    )


def run_recommended_fixed(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    initial_cash: float = BACKTEST_INITIAL_CASH,
    rebalance_freq: str = "Q",
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
    strategy_name: str = "추천 포트폴리오 (분기 리밸)",
) -> BacktestResult:
    """
    고정 target weights로 분기 리밸런싱 백테스트.

    Args:
        prices: 일별 종가 DataFrame (열=티커). NaN은 ffill 후 leading-NaN 제거.
        weights: {ticker: w}. 합=1로 정규화. prices에 없는 티커는 무시.
        rebalance_freq: pandas offset alias ('Q', 'M', 'A' 등).

    포지션 표기는 단일 자산 백테스트와 의미가 달라 항상 1로 설정.
    """
    if prices is None or prices.empty:
        return _empty_backtest_result(strategy_name, initial_cash, "empty prices")

    cols = [t for t in weights if t in prices.columns]
    if not cols:
        return _empty_backtest_result(strategy_name, initial_cash, "no overlap weights/prices")

    px = prices[cols].replace([np.inf, -np.inf], np.nan).ffill().dropna(how="all")
    if px.empty:
        return _empty_backtest_result(strategy_name, initial_cash, "all-NaN prices")
    px = px.dropna(axis=1, thresh=int(len(px) * 0.5))
    cols = list(px.columns)
    if not cols:
        return _empty_backtest_result(strategy_name, initial_cash, "no usable column")

    w = pd.Series({t: float(weights[t]) for t in cols}, dtype=float)
    if w.sum() <= 0:
        return _empty_backtest_result(strategy_name, initial_cash, "zero weight sum")
    w = w / w.sum()

    # 일별 수익률
    rets = px.pct_change().fillna(0.0)

    # 리밸런스 시점 = freq 마지막 거래일
    try:
        rebal_dates = set(px.resample(rebalance_freq).last().index)
    except Exception:
        rebal_dates = set()

    # 가중치를 매일 가지고 가되 리밸런스 날에 target으로 리셋
    cur_w = w.copy()
    daily_port_ret = []
    for dt, row in rets.iterrows():
        port_ret = float((cur_w * row).sum())
        daily_port_ret.append(port_ret)
        # 종가 후 가중치 드리프트
        gross = (cur_w * (1.0 + row))
        s = gross.sum()
        cur_w = gross / s if s > 0 else cur_w
        # 리밸런스 — 거래비용 차감 (왕복은 turnover 기반 단순화)
        if dt in rebal_dates:
            turnover = float((cur_w - w).abs().sum())
            cost = turnover * (commission + slippage)
            daily_port_ret[-1] -= cost
            cur_w = w.copy()

    rets_s = pd.Series(daily_port_ret, index=rets.index)
    equity = (1.0 + rets_s).cumprod() * float(initial_cash)
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    positions = pd.Series(1, index=equity.index, name="position")

    metrics = compute_metrics(equity, trades=[])

    return BacktestResult(
        equity_curve=equity,
        returns=rets_s,
        drawdown=drawdown,
        positions=positions,
        trades=[],
        metrics=metrics,
        initial_cash=initial_cash,
        commission=commission,
        slippage=slippage,
        strategy_name=strategy_name,
    )


def run_recommended_walkforward(
    prices: pd.DataFrame,
    profile: str,
    lookback_years: int = 2,
    rebalance_freq: str = "Q",
    initial_cash: float = BACKTEST_INITIAL_CASH,
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
    strategy_name: str = "추천 포트폴리오 (Walk-forward)",
) -> BacktestResult:
    """
    매 리밸 시점마다 직전 lookback_years 데이터로 optimize_for_profile 재실행 →
    그 가중치로 다음 리밸까지 운용. 현실적이지만 분 단위로 느릴 수 있음.

    profile: "안정" | "중립" | "공격"
    """
    from quant.portfolio import optimize_for_profile, select_primary_portfolio

    if prices is None or prices.empty:
        return _empty_backtest_result(strategy_name, initial_cash, "empty prices")

    px = prices.replace([np.inf, -np.inf], np.nan).ffill()
    if px.empty:
        return _empty_backtest_result(strategy_name, initial_cash, "all-NaN")

    # 리밸런스 캘린더
    try:
        rebal_dates = list(px.resample(rebalance_freq).last().index)
    except Exception:
        rebal_dates = []

    if len(rebal_dates) < 2:
        return _empty_backtest_result(strategy_name, initial_cash, "not enough rebalance dates")

    # 충분한 lookback이 확보되는 첫 리밸 날짜부터 시작
    lookback_days = lookback_years * 365
    start_idx = None
    for i, d in enumerate(rebal_dates):
        prior = px.loc[:d]
        if len(prior) >= max(60, int(lookback_days * 252 / 365 * 0.7)):
            start_idx = i
            break
    if start_idx is None or start_idx >= len(rebal_dates) - 1:
        return _empty_backtest_result(strategy_name, initial_cash, "insufficient history for walk-forward")

    full_returns = px.pct_change().fillna(0.0)
    equity = pd.Series(dtype=float)
    cur_w: Optional[pd.Series] = None
    cum_eq = float(initial_cash)

    for i in range(start_idx, len(rebal_dates) - 1):
        rebal_dt = rebal_dates[i]
        next_dt = rebal_dates[i + 1]

        # 1) 직전 lookback 구간 returns로 재최적화
        win_start = rebal_dt - pd.Timedelta(days=lookback_days)
        train_returns = full_returns.loc[win_start:rebal_dt].dropna(axis=1, how="any")
        if train_returns.shape[1] < 2 or train_returns.shape[0] < 60:
            new_w = cur_w
        else:
            try:
                fr = optimize_for_profile(train_returns, profile)
                primary = select_primary_portfolio(fr, profile)
                new_w = primary.weights if primary is not None else None
            except Exception as exc:
                logger.warning("walk-forward optimize failed @ %s: %s", rebal_dt, exc)
                new_w = cur_w

        # 거래비용 (turnover)
        if cur_w is not None and new_w is not None:
            common = cur_w.index.union(new_w.index)
            cw = cur_w.reindex(common, fill_value=0.0)
            nw = new_w.reindex(common, fill_value=0.0)
            turnover = float((nw - cw).abs().sum())
            cum_eq *= max(1.0 - turnover * (commission + slippage), 0.0)

        cur_w = new_w
        if cur_w is None or cur_w.sum() <= 0:
            continue

        # 2) 다음 리밸까지 운용
        seg = full_returns.loc[(full_returns.index > rebal_dt) & (full_returns.index <= next_dt)]
        seg = seg[[c for c in cur_w.index if c in seg.columns]]
        if seg.empty:
            continue
        w_local = cur_w.reindex(seg.columns).fillna(0.0)
        if w_local.sum() <= 0:
            continue
        w_local = w_local / w_local.sum()
        port_ret = (seg * w_local.values).sum(axis=1)
        seg_eq = (1.0 + port_ret).cumprod() * cum_eq
        equity = pd.concat([equity, seg_eq])
        cum_eq = float(seg_eq.iloc[-1])

    if equity.empty:
        return _empty_backtest_result(strategy_name, initial_cash, "no equity points")

    equity = equity.sort_index()
    rets_s = equity.pct_change().fillna(0.0)
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    positions = pd.Series(1, index=equity.index, name="position")

    metrics = compute_metrics(equity, trades=[])

    return BacktestResult(
        equity_curve=equity,
        returns=rets_s,
        drawdown=drawdown,
        positions=positions,
        trades=[],
        metrics=metrics,
        initial_cash=initial_cash,
        commission=commission,
        slippage=slippage,
        strategy_name=strategy_name,
    )


def compare_strategies(results: List[BacktestResult]) -> pd.DataFrame:
    """여러 BacktestResult를 한 DataFrame으로 정리해서 비교 가능하게 만듦."""
    rows = []
    for r in results:
        m = r.metrics.copy()
        m["strategy"] = r.strategy_name or "?"
        m["final_equity"] = r.final_equity
        m["total_return"] = r.total_return
        rows.append(m)
    df = pd.DataFrame(rows).set_index("strategy")
    # 보기 좋은 컬럼 순서
    preferred = [
        "total_return", "cagr", "volatility", "sharpe", "sortino", "calmar",
        "mdd", "mdd_duration", "n_trades", "win_rate", "profit_factor",
        "expectancy", "avg_bars_held", "best_day", "worst_day",
    ]
    cols = [c for c in preferred if c in df.columns] + \
           [c for c in df.columns if c not in preferred]
    return df[cols]
