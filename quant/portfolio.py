"""
Portfolio Optimization — Phase 2

목표
-----
선형대수 기반의 평균-분산(Markowitz) 최적화로 효율적 투자선(Efficient Frontier)
을 산출하고, Sharpe 최대 / 최소분산 / 목표수익률 / 리스크 패리티 4가지 핵심
포트폴리오를 제공한다. PyPortfolioOpt가 설치되어 있으면 그것을, 아니면
순수 numpy + scipy 솔버로 동일 결과를 얻도록 폴백 구현을 둔다.

수학 개요
----------
N개 자산의 일별 수익률 벡터 r_i 가 주어졌을 때:

  μ = E[r]                  # 자산별 기대수익률 (annualized)
  Σ = Cov(r)                # NxN 공분산 행렬 (annualized)
  w ∈ R^N, sum(w) = 1       # 가중치 벡터

포트폴리오 수익/분산:
  μ_p = wᵀ μ
  σ_p² = wᵀ Σ w
  Sharpe = (μ_p - r_f) / σ_p

Mean-Variance 문제 (no short, fully invested):
  min  (1/2) wᵀ Σ w - q · μᵀ w
  s.t. Σ wᵢ = 1, 0 ≤ wᵢ ≤ 1

q (risk aversion 역수) 를 0..∞로 변화시키면 Efficient Frontier 곡선이 그려진다.

폴백 솔버는 scipy.optimize.minimize(SLSQP)로 위 문제를 직접 푼다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

# PyPortfolioOpt — 있으면 사용, 없으면 폴백
try:
    from pypfopt import EfficientFrontier, expected_returns, risk_models
    from pypfopt import objective_functions
    _HAS_PYPFOPT = True
except ImportError:
    _HAS_PYPFOPT = False

from config.settings import RISK_FREE_RATE, TARGET_VOLATILITY, PROFILE_CONFIG

logger = logging.getLogger(__name__)

# 연 환산 계수 (영업일 기준)
TRADING_DAYS = 252


# ════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class PortfolioResult:
    """단일 포트폴리오 최적화 결과."""
    weights: pd.Series
    expected_return: float       # 연환산
    volatility: float            # 연환산
    sharpe: float
    name: str = ""


@dataclass
class FrontierResult:
    """Efficient Frontier + 4가지 핵심 포트폴리오."""
    mu: pd.Series
    cov: pd.DataFrame
    frontier_returns: np.ndarray   # shape (M,)
    frontier_vols: np.ndarray      # shape (M,)
    frontier_weights: np.ndarray   # shape (M, N)
    tickers: List[str]
    max_sharpe: PortfolioResult
    min_variance: PortfolioResult
    target_return: Optional[PortfolioResult] = None
    risk_parity: Optional[PortfolioResult] = None


# ════════════════════════════════════════════════════════════════════════════
# 통계 추정
# ════════════════════════════════════════════════════════════════════════════
def estimate_mu_cov(
    returns: pd.DataFrame,
    method: str = "sample",
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    일별 수익률 → 연환산 기대수익(μ) + 공분산(Σ).

    Args:
        returns: 일별 pct_change DataFrame (열=티커, 행=거래일).
        method: 'sample' | 'ledoit_wolf' (LW shrinkage, 안정성↑)

    Returns:
        (mu, cov) 모두 연환산.
    """
    if returns.empty:
        raise ValueError("estimate_mu_cov: empty returns")

    mu = returns.mean() * TRADING_DAYS

    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf().fit(returns.fillna(0.0).values)
            cov_arr = lw.covariance_ * TRADING_DAYS
            cov = pd.DataFrame(cov_arr, index=returns.columns, columns=returns.columns)
        except Exception as exc:
            logger.warning("Ledoit-Wolf failed (%s); falling back to sample cov", exc)
            cov = returns.cov() * TRADING_DAYS
    else:
        cov = returns.cov() * TRADING_DAYS

    return mu, cov


# ════════════════════════════════════════════════════════════════════════════
# 포트폴리오 메트릭
# ════════════════════════════════════════════════════════════════════════════
def portfolio_metrics(
    weights: np.ndarray,
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free: float = RISK_FREE_RATE,
) -> Tuple[float, float, float]:
    """가중치 → (expected_return, volatility, sharpe). 모두 연환산."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu.values)
    var = float(w @ cov.values @ w)
    vol = float(np.sqrt(max(var, 0.0)))
    sharpe = (ret - risk_free) / vol if vol > 1e-12 else 0.0
    return ret, vol, sharpe


# ════════════════════════════════════════════════════════════════════════════
# 폴백 솔버 (scipy SLSQP)
# ════════════════════════════════════════════════════════════════════════════
def _solve_min_variance(
    cov: pd.DataFrame,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    n = len(cov)
    w0 = np.ones(n) / n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bds = [bounds] * n
    res = minimize(
        lambda w: w @ cov.values @ w,
        w0,
        method="SLSQP",
        bounds=bds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res.x


def _solve_max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free: float,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Sharpe를 직접 최대화 (목적함수 = -Sharpe)."""
    n = len(mu)
    w0 = np.ones(n) / n

    def neg_sharpe(w):
        ret = w @ mu.values
        vol = np.sqrt(max(w @ cov.values @ w, 1e-12))
        return -(ret - risk_free) / vol

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bds = [bounds] * n
    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res.x


def _solve_target_return(
    mu: pd.Series,
    cov: pd.DataFrame,
    target: float,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """목표 수익률 = target 인 최소분산 포트폴리오."""
    n = len(mu)
    w0 = np.ones(n) / n
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "eq", "fun": lambda w, t=target: w @ mu.values - t},
    ]
    bds = [bounds] * n
    res = minimize(
        lambda w: w @ cov.values @ w,
        w0,
        method="SLSQP",
        bounds=bds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res.x


def _solve_target_volatility(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_vol: float,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """목표 변동성 ≤ target_vol 하에서 수익률 최대화."""
    n = len(mu)
    w0 = np.ones(n) / n
    constraints = [
        {"type": "eq",   "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w, tv=target_vol: tv - np.sqrt(max(w @ cov.values @ w, 1e-12))},
    ]
    bds = [bounds] * n
    res = minimize(
        lambda w: -(w @ mu.values),
        w0,
        method="SLSQP",
        bounds=bds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res.x


# ════════════════════════════════════════════════════════════════════════════
# 리스크 패리티 (Equal Risk Contribution)
# ════════════════════════════════════════════════════════════════════════════
def _solve_risk_parity(cov: pd.DataFrame) -> np.ndarray:
    """
    각 자산의 한계 리스크 기여도(Marginal Risk Contribution)가 동일해지도록
    가중치를 결정. 목적함수: Σ_i (RC_i - 1/N · σ_p)²

      RC_i = w_i · (Σ w)_i / σ_p
    """
    n = len(cov)
    w0 = np.ones(n) / n
    target_rc = 1.0 / n

    def objective(w):
        port_var = w @ cov.values @ w
        port_vol = np.sqrt(max(port_var, 1e-12))
        mrc = cov.values @ w
        rc  = w * mrc / port_vol           # absolute risk contribution
        rc_rel = rc / port_vol             # relative
        return float(np.sum((rc_rel - target_rc) ** 2))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bds = [(1e-6, 1.0)] * n  # 0 가중치 회피 (분모 0 방지)
    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return res.x


# ════════════════════════════════════════════════════════════════════════════
# 메인 API
# ════════════════════════════════════════════════════════════════════════════
def _make_portfolio(
    weights: np.ndarray,
    tickers: List[str],
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free: float,
    name: str,
) -> PortfolioResult:
    w_clean = np.where(np.abs(weights) < 1e-6, 0.0, weights)
    if w_clean.sum() > 0:
        w_clean = w_clean / w_clean.sum()
    ret, vol, sharpe = portfolio_metrics(w_clean, mu, cov, risk_free)
    return PortfolioResult(
        weights=pd.Series(w_clean, index=tickers, name="weight").round(6),
        expected_return=ret,
        volatility=vol,
        sharpe=sharpe,
        name=name,
    )


def optimize_portfolio(
    returns: pd.DataFrame,
    target_return: Optional[float] = None,
    target_volatility: Optional[float] = TARGET_VOLATILITY,
    risk_free: float = RISK_FREE_RATE,
    cov_method: str = "sample",
    n_frontier_points: int = 50,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> FrontierResult:
    """
    효율적 투자선 + 4대 핵심 포트폴리오를 한 번에 산출.

    Args:
        returns: 일별 수익률 DataFrame (열=티커)
        target_return: 목표 연 수익률 (None이면 target_return 포트폴리오 생략)
        target_volatility: 목표 연 변동성 (기본 15%)
        risk_free: 무위험 수익률 (기본 3.5%)
        cov_method: 'sample' | 'ledoit_wolf'
        n_frontier_points: 프론티어 곡선 샘플 수
        bounds: 자산별 가중치 범위 (기본 long-only)

    Returns:
        FrontierResult
    """
    if returns is None or returns.empty:
        raise ValueError("optimize_portfolio: empty returns")
    if returns.shape[1] < 2:
        raise ValueError("Need at least 2 assets for optimization")

    # NaN 정렬: ffill 후 leading-NaN drop
    returns = returns.replace([np.inf, -np.inf], np.nan).ffill().dropna(how="any")
    if returns.shape[0] < 60:
        raise ValueError(f"Need >= 60 aligned rows, got {returns.shape[0]}")

    tickers = list(returns.columns)

    # 1) μ, Σ 추정 (연환산)
    mu, cov = estimate_mu_cov(returns, method=cov_method)

    # 2) 4대 포트폴리오
    if not _HAS_SCIPY:
        raise ImportError("scipy is required for portfolio optimization")

    w_minvar = _solve_min_variance(cov, bounds=bounds)
    w_maxsr  = _solve_max_sharpe(mu, cov, risk_free, bounds=bounds)

    pf_minvar = _make_portfolio(w_minvar, tickers, mu, cov, risk_free, "MinVariance")
    pf_maxsr  = _make_portfolio(w_maxsr,  tickers, mu, cov, risk_free, "MaxSharpe")

    pf_target_ret = None
    if target_return is not None:
        try:
            w_tgt_ret = _solve_target_return(mu, cov, target_return, bounds=bounds)
            pf_target_ret = _make_portfolio(
                w_tgt_ret, tickers, mu, cov, risk_free, f"TargetReturn={target_return:.1%}"
            )
        except Exception as exc:
            logger.warning("target_return optimization failed: %s", exc)

    # 리스크 패리티 — 별도 객체
    try:
        w_rp = _solve_risk_parity(cov)
        pf_rp = _make_portfolio(w_rp, tickers, mu, cov, risk_free, "RiskParity")
    except Exception as exc:
        logger.warning("risk parity failed: %s", exc)
        pf_rp = None

    # 3) Efficient Frontier 샘플링 (μ_min ~ μ_max 사이의 목표 수익률 스윕)
    mu_min = float(min(mu.min(), pf_minvar.expected_return))
    mu_max = float(mu.max())
    if mu_max - mu_min < 1e-6:
        targets = np.array([mu_min])
    else:
        targets = np.linspace(mu_min, mu_max, n_frontier_points)

    frontier_w   = []
    frontier_ret = []
    frontier_vol = []
    for t in targets:
        try:
            w_t = _solve_target_return(mu, cov, t, bounds=bounds)
            r_t, v_t, _ = portfolio_metrics(w_t, mu, cov, risk_free)
            frontier_w.append(w_t)
            frontier_ret.append(r_t)
            frontier_vol.append(v_t)
        except Exception:
            continue

    return FrontierResult(
        mu=mu,
        cov=cov,
        frontier_returns=np.array(frontier_ret),
        frontier_vols=np.array(frontier_vol),
        frontier_weights=np.array(frontier_w) if frontier_w else np.empty((0, len(tickers))),
        tickers=tickers,
        max_sharpe=pf_maxsr,
        min_variance=pf_minvar,
        target_return=pf_target_ret,
        risk_parity=pf_rp,
    )


def optimize_for_profile(
    returns: pd.DataFrame,
    profile: str,
    risk_free: float = RISK_FREE_RATE,
) -> FrontierResult:
    """
    리스크 프로필("안정"/"중립"/"공격") → PROFILE_CONFIG 매핑 → optimize_portfolio 호출.

    각 프로필의 bounds·target_return·target_vol·cov_method를 settings.PROFILE_CONFIG에서
    읽어와 일관되게 적용한다. 결과 FrontierResult의 어떤 포트폴리오를 대표로 보여줄지는
    호출자가 PROFILE_CONFIG[profile]["primary"] 로 결정.
    """
    if profile not in PROFILE_CONFIG:
        raise ValueError(f"Unknown risk profile: {profile} (allowed: {list(PROFILE_CONFIG)})")
    cfg = PROFILE_CONFIG[profile]
    return optimize_portfolio(
        returns,
        target_return     = cfg["target_return"],
        target_volatility = cfg["target_volatility"],
        risk_free         = risk_free,
        cov_method        = cfg["cov_method"],
        bounds            = cfg["bounds"],
    )


def select_primary_portfolio(fr: FrontierResult, profile: str) -> Optional["PortfolioResult"]:
    """프로필에 맞는 대표 포트폴리오 1개 반환 (없으면 max_sharpe로 fallback)."""
    if profile not in PROFILE_CONFIG:
        return fr.max_sharpe
    key = PROFILE_CONFIG[profile].get("primary", "max_sharpe")
    primary = getattr(fr, key, None)
    return primary or fr.max_sharpe or fr.min_variance


# ════════════════════════════════════════════════════════════════════════════
# 보조 유틸 — 포지션 사이즈 / 백테스팅 호환
# ════════════════════════════════════════════════════════════════════════════
def discrete_allocation(
    weights: pd.Series,
    latest_prices: pd.Series,
    total_value: float,
) -> Tuple[Dict[str, int], float]:
    """
    연속 가중치 → 정수 주식 수로 변환.

    Greedy descent: 가중치 큰 자산부터 채워나가며 잔액으로 매수 가능 수량을
    배정한다. PyPortfolioOpt의 DiscreteAllocation과 동일한 원리.

    Args:
        weights:       sum=1 인 연속 가중치
        latest_prices: 동일 인덱스의 최신 가격
        total_value:   투자 총액

    Returns:
        (allocation_dict, leftover_cash)
    """
    if not np.isclose(weights.sum(), 1.0, atol=1e-3):
        weights = weights / weights.sum()

    target_value = weights * total_value
    shares: Dict[str, int] = {}
    cash = float(total_value)

    # 큰 비중부터
    for ticker in target_value.sort_values(ascending=False).index:
        price = float(latest_prices[ticker])
        if price <= 0 or np.isnan(price):
            shares[ticker] = 0
            continue
        target_v = float(target_value[ticker])
        n = int(target_v // price)
        if n * price > cash:
            n = int(cash // price)
        shares[ticker] = n
        cash -= n * price

    # 남은 현금으로 가능한 종목 추가 매수
    for ticker in target_value.sort_values(ascending=False).index:
        price = float(latest_prices[ticker])
        if price <= 0 or np.isnan(price):
            continue
        while cash >= price and shares[ticker] * price < target_value[ticker] * 1.05:
            shares[ticker] += 1
            cash -= price

    return shares, max(cash, 0.0)


def backtest_weights(
    returns: pd.DataFrame,
    weights: pd.Series,
    rebalance: str = "ME",
) -> pd.Series:
    """
    고정 가중치 (또는 정기 리밸런스) 백테스트 — 누적 수익곡선 반환.

    rebalance: 'D' 매일 / 'W' 주간 / 'ME' 월말 / None 한 번만
    """
    aligned_w = weights.reindex(returns.columns).fillna(0.0)
    if rebalance is None:
        port_ret = returns @ aligned_w.values
    else:
        # pandas 2.x deprecation: 'M' → 'ME'
        freq = {"M": "ME", "W": "W", "D": "D"}.get(rebalance, rebalance)
        # 리밸런스 시점에서 가중치 리셋, 사이 구간은 자연 드리프트
        rb_dates = returns.resample(freq).first().index
        port_ret_list = []
        cur_w = aligned_w.values.copy()
        prev_dt = returns.index[0]
        for dt, row in returns.iterrows():
            if dt in rb_dates and dt != prev_dt:
                cur_w = aligned_w.values.copy()
            r = float(np.dot(cur_w, row.values))
            port_ret_list.append(r)
            # drift: w_i ← w_i (1 + r_i) / (1 + r_p)
            growth = 1.0 + row.values
            new_w = cur_w * growth
            cur_w = new_w / new_w.sum()
            prev_dt = dt
        port_ret = pd.Series(port_ret_list, index=returns.index)

    cumulative = (1.0 + port_ret).cumprod()
    cumulative.name = "equity_curve"
    return cumulative


def equity_metrics(equity_curve: pd.Series, risk_free: float = RISK_FREE_RATE) -> Dict[str, float]:
    """누적 곡선 → 핵심 성과 지표."""
    ret = equity_curve.pct_change().dropna()
    if ret.empty:
        return {}
    cagr = float(equity_curve.iloc[-1] ** (TRADING_DAYS / len(ret)) - 1.0)
    vol  = float(ret.std() * np.sqrt(TRADING_DAYS))
    sharpe = (cagr - risk_free) / vol if vol > 0 else 0.0
    # MDD
    rolling_max = equity_curve.cummax()
    drawdown = equity_curve / rolling_max - 1.0
    mdd = float(drawdown.min())
    win_rate = float((ret > 0).sum() / len(ret))
    return {
        "cagr":       cagr,
        "volatility": vol,
        "sharpe":     sharpe,
        "mdd":        mdd,
        "win_rate":   win_rate,
        "n_days":     int(len(ret)),
    }
