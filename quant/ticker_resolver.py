"""
Ticker Resolver — 한글 종목명 / 영문명 / 티커 모두 받아 정규 티커로 변환.

지원 입력:
  - "NVDA"            → "NVDA"          (US 영문 그대로)
  - "005930.KS"       → "005930.KS"      (이미 정규형)
  - "005930"          → "005930.KS"      (6자리 → 기본 KOSPI 가정)
  - "삼성전자"         → "005930.KS"      (KEY_STOCKS or pykrx 매칭)
  - "현대"            → AmbiguousTickerError(candidates=[...])

설계:
  - pykrx 호출은 비싸므로(~10초) 한국 종목 검색 첫 호출 시 lazy load.
  - quant.scanner.get_kospi_universe / get_kosdaq_universe 의 캐시를 그대로 활용.
  - resolver는 "정규 티커" 반환만 담당. yfinance .KQ 빈 df 폴백은 호출자에서 처리.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# 영문 1~5자(US) 또는 6자리.KS/.KQ 형식 → 이미 정규 티커로 간주
_TICKER_RE = re.compile(r"^[A-Z]{1,5}$|^\d{6}\.K[SQ]$")
_BARE_KR_RE = re.compile(r"^\d{6}$")


# 모듈 내 캐시: name → (ticker, market)
_KR_NAME_TO_CODE: Dict[str, Tuple[str, str]] = {}
_KR_LOADED = False
_LAST_LOAD_ERROR: str = ""


class AmbiguousTickerError(Exception):
    """여러 후보가 매칭됐을 때 호출자가 disambiguate하도록 raise."""

    def __init__(self, candidates: List[Tuple[str, str]]):
        self.candidates = candidates
        super().__init__(f"여러 후보 매칭: {len(candidates)}개")


@dataclass
class ResolveOutcome:
    """try_resolve 결과 — raise 하지 않고 결과 + 후보 + 에러를 한 번에 반환."""
    ticker:     str = ""
    name:       str = ""
    candidates: List[Tuple[str, str]] = field(default_factory=list)
    error:      str = ""


def looks_like_ticker(s: str) -> bool:
    """이미 정규 티커 형식인지."""
    return bool(_TICKER_RE.match(s.strip().upper()))


def _load_krx_maps() -> None:
    """KOSPI + KOSDAQ name→ticker 맵을 lazy로 채움. 첫 호출만 실제 작업."""
    global _KR_LOADED, _LAST_LOAD_ERROR
    if _KR_LOADED:
        return
    try:
        # 지연 import — 모듈 로딩 시 pykrx를 무조건 끌어오지 않음
        from quant.scanner import get_kospi_universe, get_kosdaq_universe
    except Exception as exc:
        logger.warning("scanner 유니버스 로더 import 실패: %s", exc)
        _LAST_LOAD_ERROR = repr(exc)
        _KR_LOADED = True  # 다시 시도 안 함
        return

    try:
        for ticker, name in get_kospi_universe():
            if name and name not in _KR_NAME_TO_CODE:
                _KR_NAME_TO_CODE[name] = (ticker, "KOSPI")
    except Exception as exc:
        logger.warning("KOSPI 유니버스 로드 실패: %s", exc)
        _LAST_LOAD_ERROR = repr(exc)
    try:
        for ticker, name in get_kosdaq_universe():
            if name and name not in _KR_NAME_TO_CODE:
                _KR_NAME_TO_CODE[name] = (ticker, "KOSDAQ")
    except Exception as exc:
        logger.warning("KOSDAQ 유니버스 로드 실패: %s", exc)
        _LAST_LOAD_ERROR = repr(exc)

    _KR_LOADED = True
    logger.info("ticker_resolver: %d개 한국 종목명 매핑 로드", len(_KR_NAME_TO_CODE))


def get_load_status() -> Tuple[bool, int, str]:
    """(loaded, dict_size, last_error) — 사이드바에서 pykrx 사전 상태 표시용."""
    return (_KR_LOADED, len(_KR_NAME_TO_CODE), _LAST_LOAD_ERROR)


def force_reload() -> None:
    """KRX 종목 맵 강제 재로드 (디버깅 / pykrx 일시 장애 후 복구용)."""
    global _KR_LOADED, _LAST_LOAD_ERROR
    _KR_NAME_TO_CODE.clear()
    _KR_LOADED = False
    _LAST_LOAD_ERROR = ""
    _load_krx_maps()


def _key_stocks_lookup(query: str) -> Optional[str]:
    """modules.market_data.KEY_STOCKS 정확/공백무시 매칭."""
    try:
        from modules.market_data import KEY_STOCKS
    except Exception:
        return None
    q_norm = query.replace(" ", "")
    for name, ticker in KEY_STOCKS.items():
        if name == query or name.replace(" ", "") == q_norm:
            return ticker
    return None


def resolve_ticker(query: str) -> str:
    """
    주어진 입력을 정규 티커 1개로 변환.

    Raises:
        ValueError: 빈 입력 또는 매칭 실패.
        AmbiguousTickerError: 부분문자열 매칭 결과가 2개 이상.
    """
    q = (query or "").strip()
    if not q:
        raise ValueError("빈 입력")

    # 1) 6자리 숫자 → KOSPI .KS 가정
    if _BARE_KR_RE.match(q):
        return f"{q}.KS"

    # 2) KEY_STOCKS 빠른 매칭 (이름 우선 — "Apple" → "AAPL" 같은 케이스)
    fast = _key_stocks_lookup(q)
    if fast:
        return fast

    # 3) 이미 정규 티커 (원본 또는 대문자화 후)
    if looks_like_ticker(q) or looks_like_ticker(q.upper()):
        return q.upper()

    # 4) pykrx 한국 종목명 정확 매칭
    _load_krx_maps()
    if q in _KR_NAME_TO_CODE:
        return _KR_NAME_TO_CODE[q][0]

    # 5) prefix 매칭 우선 — "알루코" 같은 짧은 입력의 모호성 감소
    q_norm = q.replace(" ", "").lower()
    prefix_hits: List[Tuple[str, str]] = []  # [(name, ticker)]
    substr_hits: List[Tuple[str, str]] = []
    for name, (ticker, _market) in _KR_NAME_TO_CODE.items():
        n_norm = name.replace(" ", "").lower()
        if n_norm == q_norm:
            return ticker  # 정확 일치(공백/대소문자 무시) — 즉시 반환
        if n_norm.startswith(q_norm):
            prefix_hits.append((name, ticker))
        elif q_norm in n_norm:
            substr_hits.append((name, ticker))

    # prefix 1개 → 즉시 반환
    if len(prefix_hits) == 1:
        return prefix_hits[0][1]

    # prefix 다수 → AmbiguousTickerError
    if len(prefix_hits) >= 2:
        prefix_hits.sort(key=lambda x: len(x[0]))
        raise AmbiguousTickerError(prefix_hits[:10])

    # prefix 0개 + substring 매칭으로 fallback
    if len(substr_hits) == 1:
        return substr_hits[0][1]
    if len(substr_hits) >= 2:
        substr_hits.sort(key=lambda x: len(x[0]))
        raise AmbiguousTickerError(substr_hits[:10])

    raise ValueError(f"종목을 찾을 수 없습니다: {query!r}")


def try_resolve(query: str) -> ResolveOutcome:
    """
    절대 raise 하지 않는 resolve 래퍼. 라이브 미리보기/UI 검증용.

    Returns:
        ResolveOutcome — ticker(매칭), name(역검색), candidates(모호), error(미매칭)
    """
    if not (query or "").strip():
        return ResolveOutcome()
    try:
        t = resolve_ticker(query)
        return ResolveOutcome(ticker=t, name=lookup_name(t))
    except AmbiguousTickerError as exc:
        return ResolveOutcome(candidates=list(exc.candidates))
    except Exception as exc:
        return ResolveOutcome(error=str(exc))


def lookup_name(ticker: str) -> str:
    """티커 → 한글/영문 종목명. 못 찾으면 빈 문자열."""
    t = (ticker or "").strip().upper()
    if not t:
        return ""

    # KEY_STOCKS 역검색
    try:
        from modules.market_data import KEY_STOCKS
        for name, code in KEY_STOCKS.items():
            if code.upper() == t:
                return name
    except Exception:
        pass

    # 한국 티커면 pykrx 매핑 활용
    if t.endswith(".KS") or t.endswith(".KQ"):
        _load_krx_maps()
        for name, (code, _m) in _KR_NAME_TO_CODE.items():
            if code.upper() == t:
                return name
    return ""
