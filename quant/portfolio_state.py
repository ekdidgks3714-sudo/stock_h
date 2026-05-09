"""
Portfolio State — 사용자 보유 포트폴리오 영속화.

저장 위치: data/user_portfolio.json
스키마:
{
  "cash": {"USD": 1000.0, "KRW": 5000000.0},
  "holdings": [
    {"ticker": "NVDA", "name": "NVIDIA", "shares": 10,
     "avg_price": 450.0, "currency": "USD"},
    ...
  ],
  "updated_at": "2026-05-08T10:00:00"
}

- 통화는 USD/KRW 별도 추적 (FX 환산 안 함)
- 보유 수량은 정수만 허용 (USD/KRW 무관). 분수주 사용자는 반올림 후 저장.
- 원자적 쓰기: tempfile + os.replace (Windows 호환을 위해 같은 디렉터리에 tempfile)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Literal

logger = logging.getLogger(__name__)

Currency = Literal["USD", "KRW"]

PORTFOLIO_PATH = Path("data") / "user_portfolio.json"


@dataclass
class Holding:
    ticker:    str
    shares:    int
    avg_price: float
    currency:  Currency = "USD"
    name:      str = ""


@dataclass
class PortfolioState:
    cash_usd:   float = 0.0
    cash_krw:   float = 0.0
    holdings:   List[Holding] = field(default_factory=list)
    updated_at: str = ""
    # 레거시 분수 보유수량이 정수로 반올림되었는지 여부 (UI에 한 번 알림용)
    has_legacy_round: bool = False


def load_portfolio(path: Path = PORTFOLIO_PATH) -> PortfolioState:
    """JSON에서 PortfolioState 복원. 파일 없으면 빈 상태."""
    if not path.exists():
        return PortfolioState()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("포트폴리오 로드 실패 (%s): %s", path, exc)
        return PortfolioState()

    cash = raw.get("cash") or {}
    holdings_raw = raw.get("holdings") or []
    holdings: List[Holding] = []
    has_legacy_round = False
    for h in holdings_raw:
        try:
            raw_shares = float(h.get("shares", 0) or 0)
            shares_int = int(round(raw_shares))
            if abs(raw_shares - shares_int) > 1e-9:
                has_legacy_round = True
                logger.info(
                    "legacy fractional share rounded: %s %.4f -> %d",
                    h.get("ticker", ""), raw_shares, shares_int,
                )
            holdings.append(Holding(
                ticker    = str(h.get("ticker", "")).strip(),
                name      = str(h.get("name", "")),
                shares    = shares_int,
                avg_price = float(h.get("avg_price", 0) or 0),
                currency  = h.get("currency", "USD") if h.get("currency") in ("USD", "KRW") else "USD",
            ))
        except Exception as exc:
            logger.warning("holding 파싱 실패 %s: %s", h, exc)

    return PortfolioState(
        cash_usd   = float(cash.get("USD", 0) or 0),
        cash_krw   = float(cash.get("KRW", 0) or 0),
        holdings   = holdings,
        updated_at = str(raw.get("updated_at", "")),
        has_legacy_round = has_legacy_round,
    )


def save_portfolio(state: PortfolioState, path: Path = PORTFOLIO_PATH) -> None:
    """원자적 쓰기로 저장. updated_at은 호출 시점으로 갱신."""
    state.updated_at = datetime.now().isoformat(timespec="seconds")
    # 저장 후에는 마이그레이션 알림 끔
    state.has_legacy_round = False

    payload = {
        "cash": {"USD": float(state.cash_usd), "KRW": float(state.cash_krw)},
        "holdings": [
            {
                "ticker":    h.ticker,
                "name":      h.name,
                "shares":    int(h.shares),
                "avg_price": float(h.avg_price),
                "currency":  h.currency,
            }
            for h in state.holdings
        ],
        "updated_at": state.updated_at,
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    # 같은 디렉터리에 tempfile 만들고 os.replace로 원자적 교체 (Windows 호환)
    fd, tmp = tempfile.mkstemp(prefix=".portfolio_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        # 실패 시 임시파일 정리
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise

    logger.info("포트폴리오 저장 완료: %s (보유 %d종목)", path, len(state.holdings))
