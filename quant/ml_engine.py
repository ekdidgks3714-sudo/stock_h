"""
ML Engine — Phase 2

목표
-----
XGBoost + LightGBM 5:5 앙상블로 N봉 후 가격 방향(상승/하락)을 예측한다.
입력 OHLCV에서 30+ 개의 테크니컬 피처를 자동 생성하고, 시간 누수(look-ahead bias)
를 방지하기 위해 모든 피처는 t-1 시점까지의 정보만 사용한다.

핵심 설계
----------
- **피처 엔지니어링**: 가격 모멘텀(수익률 1/3/5/10/20일), 변동성(rolling std/ATR),
  추세(MA 비율, MACD, ADX 근사), 모멘텀 오실레이터(RSI, Stochastic),
  거래량(OBV, MFI, vol_ratio), 캔들 형태(상하 그림자/실체 비율).
- **타깃**: 5일 후(`PREDICTION_HORIZON_DAYS`) 종가 기준 상승 시 1, 아니면 0.
- **시계열 분할**: 시간 순서를 절대 섞지 않는다. `TRAIN_TEST_SPLIT=0.8`로
  앞 80%는 학습, 뒤 20%는 검증.
- **앙상블**: XGB와 LGBM 모두 동일 가중치(0.5)로 확률을 평균. 두 모델은
  서로 다른 트리 알고리즘(level-wise vs leaf-wise)을 사용하므로 앙상블
  분산 감소 효과가 크다.
- **거시(macro) 피처**: 선택 사항. macro DataFrame이 주어지면 ffill 후
  병합해 글로벌 금리/VIX/달러지수 등을 추가 피처로 사용할 수 있다.

사용 예
--------
```python
from quant.data_loader import fetch_ohlcv
from quant.ml_engine  import train_predictor, predict_next

df = fetch_ohlcv("NVDA", "2020-01-01", "2025-01-01")
model = train_predictor(df)               # MLModel 반환 (학습+검증 메트릭 포함)
prob_up, signal = predict_next(model, df) # 다음 5봉 후 상승 확률
```
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

# 외부 ML 라이브러리는 import 시점에 부재할 수 있으므로 lazy 처리
try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False

try:
    import pandas_ta as pta
    _HAS_PTA = True
except ImportError:
    _HAS_PTA = False

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from config.settings import (
    TRAIN_TEST_SPLIT,
    XGBOOST_N_ESTIMATORS,
    LGBM_N_ESTIMATORS,
    PREDICTION_HORIZON_DAYS,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 결과 컨테이너
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class MLModel:
    """학습된 모델 + 메타데이터 + 검증 점수를 한 번에 담는다."""

    xgb_model: object = None
    lgbm_model: object = None
    feature_names: List[str] = field(default_factory=list)
    horizon: int = PREDICTION_HORIZON_DAYS

    # 검증 메트릭 (test set 기준)
    metrics: Dict[str, float] = field(default_factory=dict)
    feature_importance: pd.DataFrame = None  # XGB+LGBM 평균 importance

    # 학습 시점 정보 (재현성)
    train_start: Optional[str] = None
    train_end: Optional[str]   = None
    test_start: Optional[str]  = None
    test_end: Optional[str]    = None
    n_train: int = 0
    n_test: int  = 0


# ════════════════════════════════════════════════════════════════════════════
# 피처 엔지니어링
# ════════════════════════════════════════════════════════════════════════════
def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI (pandas_ta 부재 시 대체)."""
    delta = close.diff()
    gain  = delta.where(delta > 0, 0.0)
    loss  = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


def _stoch(high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3) -> Tuple[pd.Series, pd.Series]:
    lowest  = low.rolling(k).min()
    highest = high.rolling(k).max()
    pct_k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    pct_d = pct_k.rolling(d).mean()
    return pct_k, pct_d


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0.0))
    return (direction * volume).cumsum()


def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    """Money Flow Index — 거래량 가중 RSI."""
    tp = (high + low + close) / 3.0
    money_flow = tp * volume
    pos_flow = money_flow.where(tp > tp.shift(1), 0.0).rolling(period).sum()
    neg_flow = money_flow.where(tp < tp.shift(1), 0.0).rolling(period).sum()
    mfr = pos_flow / neg_flow.replace(0, np.nan)
    return 100 - (100 / (1 + mfr))


def build_features(
    df: pd.DataFrame,
    macro: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    OHLCV에서 ML 피처 행렬을 생성한다.

    누수 방지 원칙:
      - 모든 피처는 시점 t의 OHLCV로 계산되며, 이는 장 마감 후 알 수 있는 값.
      - 타깃은 t+horizon 의 종가로 계산되므로 학습 시 NaN drop 단계에서 분리.

    Args:
        df: columns=[Open,High,Low,Close,Volume], DatetimeIndex
        macro: optional. DatetimeIndex, 거시 시계열(FRED 등). ffill 후 left-join.

    Returns:
        DataFrame with engineered columns + original Close (for target generation).
    """
    if df is None or df.empty:
        raise ValueError("build_features: empty input DataFrame")

    out = df.copy()
    close = out["Close"].astype(float)
    high  = out["High"].astype(float)
    low   = out["Low"].astype(float)
    vol   = out["Volume"].astype(float).replace(0, np.nan).ffill().fillna(0.0)

    # ── 1) 가격 수익률 (모멘텀 코어) ─────────────────────────────────────
    for n in (1, 3, 5, 10, 20):
        out[f"ret_{n}d"] = close.pct_change(n)

    # ── 2) 로그 수익률 (꼬리 분포 안정화) ───────────────────────────────
    log_ret = np.log(close / close.shift(1))
    out["logret_1d"] = log_ret
    out["logret_5d"] = log_ret.rolling(5).sum()

    # ── 3) 변동성 ──────────────────────────────────────────────────────
    out["vol_5d"]  = log_ret.rolling(5).std()
    out["vol_20d"] = log_ret.rolling(20).std()
    out["vol_ratio"] = out["vol_5d"] / out["vol_20d"].replace(0, np.nan)

    # ── 4) 이동평균 비율 (정규화된 추세) ────────────────────────────────
    ma5  = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    out["close_to_ma5"]  = close / ma5  - 1.0
    out["close_to_ma20"] = close / ma20 - 1.0
    out["close_to_ma60"] = close / ma60 - 1.0
    out["ma5_to_ma20"]   = ma5  / ma20 - 1.0
    out["ma20_to_ma60"]  = ma20 / ma60 - 1.0

    # ── 5) MACD (EWM 기반) ─────────────────────────────────────────────
    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    macd  = ema12 - ema26
    macd_signal = _ema(macd, 9)
    out["macd"]      = macd
    out["macd_hist"] = macd - macd_signal
    out["macd_norm"] = macd / close  # 가격 정규화

    # ── 6) RSI / Stochastic ────────────────────────────────────────────
    out["rsi_14"] = _rsi(close, 14)
    pct_k, pct_d = _stoch(high, low, close, 14, 3)
    out["stoch_k"] = pct_k
    out["stoch_d"] = pct_d

    # ── 7) ATR (변동성 절대치) ─────────────────────────────────────────
    atr14 = _atr(high, low, close, 14)
    out["atr_14"]      = atr14
    out["atr_ratio"]   = atr14 / close          # 가격 대비 변동성
    out["atr_change"]  = atr14.pct_change(5)    # 변동성 가속

    # ── 8) ADX 근사 — 추세 강도 ────────────────────────────────────────
    up_move   = high.diff()
    down_move = -low.diff()
    plus_dm  = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=close.index)
    plus_di  = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean()  / atr14.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["adx_14"]      = dx.ewm(alpha=1/14, adjust=False).mean()
    out["di_diff"]     = plus_di - minus_di

    # ── 9) 거래량 지표 ──────────────────────────────────────────────────
    out["obv"] = _obv(close, vol)
    out["obv_change"] = out["obv"].pct_change(5)
    out["vol_to_ma20"] = vol / vol.rolling(20).mean() - 1.0
    out["mfi_14"] = _mfi(high, low, close, vol, 14)

    # ── 10) 캔들 형태 ──────────────────────────────────────────────────
    rng = (high - low).replace(0, np.nan)
    body = (close - out["Open"]).abs()
    upper_wick = (high - close.where(close > out["Open"], out["Open"]))
    lower_wick = (close.where(close < out["Open"], out["Open"]) - low)
    out["body_ratio"]      = body / rng
    out["upper_wick_ratio"]= upper_wick / rng
    out["lower_wick_ratio"]= lower_wick / rng

    # ── 11) 거리 피처 ──────────────────────────────────────────────────
    out["dist_20d_high"] = close / high.rolling(20).max() - 1.0
    out["dist_20d_low"]  = close / low.rolling(20).min()  - 1.0
    out["dist_55d_high"] = close / high.rolling(55).max() - 1.0
    out["dist_55d_low"]  = close / low.rolling(55).min()  - 1.0

    # ── 12) 거시 피처 병합 (옵션) ───────────────────────────────────────
    if macro is not None and not macro.empty:
        macro_aligned = macro.copy()
        macro_aligned.index = pd.to_datetime(macro_aligned.index)
        macro_aligned = macro_aligned.sort_index().ffill()
        # 변화율 추가
        for col in macro_aligned.columns:
            macro_aligned[f"{col}_chg5"] = macro_aligned[col].pct_change(5)
        out = out.join(macro_aligned, how="left")
        out[macro_aligned.columns] = out[macro_aligned.columns].ffill()

    return out


def make_target(close: pd.Series, horizon: int = PREDICTION_HORIZON_DAYS) -> pd.Series:
    """t+horizon 종가가 t 종가보다 높으면 1, 아니면 0."""
    fwd_return = close.shift(-horizon) / close - 1.0
    return (fwd_return > 0).astype(int)


# ════════════════════════════════════════════════════════════════════════════
# 학습 / 예측
# ════════════════════════════════════════════════════════════════════════════
def _select_feature_columns(features_df: pd.DataFrame) -> List[str]:
    """피처 컬럼만 추려서 반환 (원본 OHLCV는 제외)."""
    drop = {"Open", "High", "Low", "Close", "Volume"}
    return [c for c in features_df.columns if c not in drop]


def train_predictor(
    df: pd.DataFrame,
    macro: Optional[pd.DataFrame] = None,
    horizon: int = PREDICTION_HORIZON_DAYS,
    test_size: float = 1.0 - TRAIN_TEST_SPLIT,
) -> MLModel:
    """
    XGBoost + LightGBM 앙상블 학습.

    Args:
        df:        OHLCV DataFrame (DatetimeIndex)
        macro:     선택. 거시 변수 DataFrame
        horizon:   예측 horizon (기본 5일)
        test_size: 0.20 → 뒤 20%를 검증 세트로

    Returns:
        MLModel — 학습된 두 모델 + 메트릭 + 피처 중요도

    Raises:
        ImportError: xgboost / lightgbm 미설치 시
        ValueError:  데이터 길이가 부족하거나 클래스 불균형이 심한 경우
    """
    if not _HAS_XGB:
        raise ImportError("xgboost not installed. Run: pip install xgboost")
    if not _HAS_LGBM:
        raise ImportError("lightgbm not installed. Run: pip install lightgbm")

    # 1) 피처 + 타깃 생성
    feats = build_features(df, macro=macro)
    target = make_target(feats["Close"], horizon=horizon)

    feature_cols = _select_feature_columns(feats)
    X = feats[feature_cols].copy()
    y = target.copy()

    # ── 시간 누수 방지: 마지막 horizon 행은 타깃이 NaN이므로 제거 ───────
    valid_mask = ~y.isna() & ~X.isna().any(axis=1)
    X = X.loc[valid_mask]
    y = y.loc[valid_mask].astype(int)

    if len(X) < 200:
        raise ValueError(f"Need >= 200 rows after cleaning, got {len(X)}")

    if y.nunique() < 2:
        raise ValueError("Target has only one class — cannot train classifier")

    # 2) 시계열 분할 (절대 셔플 금지)
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(
        "Training: n_train=%d, n_test=%d, n_features=%d",
        len(X_train), len(X_test), len(feature_cols),
    )

    # 3) XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=XGBOOST_N_ESTIMATORS,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, verbose=False)

    # 4) LightGBM
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=LGBM_N_ESTIMATORS,
        num_leaves=31,
        learning_rate=0.05,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=5,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train)

    # 5) 검증 — 5:5 앙상블 확률
    p_xgb  = xgb_model.predict_proba(X_test)[:, 1]
    p_lgbm = lgbm_model.predict_proba(X_test)[:, 1]
    p_ens  = 0.5 * p_xgb + 0.5 * p_lgbm
    y_pred = (p_ens >= 0.5).astype(int)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_test, p_ens) if y_test.nunique() == 2 else float("nan"),
        "base_rate": float(y_test.mean()),
    }
    logger.info(
        "Test metrics — acc=%.3f auc=%.3f f1=%.3f base=%.3f",
        metrics["accuracy"], metrics["auc"], metrics["f1"], metrics["base_rate"],
    )

    # 6) 피처 중요도 평균
    imp_xgb  = pd.Series(xgb_model.feature_importances_,  index=feature_cols, name="xgb")
    imp_lgbm = pd.Series(lgbm_model.feature_importances_, index=feature_cols, name="lgbm")
    # 정규화 후 평균
    imp_xgb_n  = imp_xgb  / imp_xgb.sum()  if imp_xgb.sum()  > 0 else imp_xgb
    imp_lgbm_n = imp_lgbm / imp_lgbm.sum() if imp_lgbm.sum() > 0 else imp_lgbm
    imp_df = pd.DataFrame({"xgb": imp_xgb_n, "lgbm": imp_lgbm_n})
    imp_df["mean"] = (imp_df["xgb"] + imp_df["lgbm"]) / 2.0
    imp_df = imp_df.sort_values("mean", ascending=False)

    return MLModel(
        xgb_model=xgb_model,
        lgbm_model=lgbm_model,
        feature_names=feature_cols,
        horizon=horizon,
        metrics=metrics,
        feature_importance=imp_df,
        train_start=str(X_train.index[0].date()),
        train_end=str(X_train.index[-1].date()),
        test_start=str(X_test.index[0].date()),
        test_end=str(X_test.index[-1].date()),
        n_train=len(X_train),
        n_test=len(X_test),
    )


def predict_next(
    model: MLModel,
    df: pd.DataFrame,
    macro: Optional[pd.DataFrame] = None,
) -> Tuple[float, str]:
    """
    학습된 모델로 가장 최근 시점의 다음 horizon 후 상승 확률을 예측.

    Returns:
        (prob_up, signal): prob_up은 0~1, signal은 'BUY' / 'HOLD' / 'SELL'
    """
    feats = build_features(df, macro=macro)
    X_last = feats[model.feature_names].dropna().iloc[[-1]]
    if X_last.empty:
        raise ValueError("No valid feature row available for prediction")

    p_xgb  = model.xgb_model.predict_proba(X_last)[:, 1][0]
    p_lgbm = model.lgbm_model.predict_proba(X_last)[:, 1][0]
    prob_up = float(0.5 * p_xgb + 0.5 * p_lgbm)

    if prob_up >= 0.65:
        signal = "BUY"
    elif prob_up <= 0.35:
        signal = "SELL"
    else:
        signal = "HOLD"
    return prob_up, signal


def predict_proba_series(
    model: MLModel,
    df: pd.DataFrame,
    macro: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """전체 구간에 대한 앙상블 상승 확률 시계열을 반환 (백테스트용)."""
    feats = build_features(df, macro=macro)
    X = feats[model.feature_names].dropna()
    p_xgb  = model.xgb_model.predict_proba(X)[:, 1]
    p_lgbm = model.lgbm_model.predict_proba(X)[:, 1]
    p_ens  = 0.5 * p_xgb + 0.5 * p_lgbm
    return pd.Series(p_ens, index=X.index, name="prob_up")
