"""
Gemini 2.5 연동 레이어 (google-genai SDK 사용).
시장 텍스트 → Top 3 섹터 분석 / 밸류체인 JSON 자동 생성 두 가지 기능을 제공한다.
"""

import json
import os
import re
import textwrap
from datetime import date

from google import genai

DEFAULT_MODEL = "gemini-2.5-flash"


# ── 내부 유틸 ────────────────────────────────────────────────────────

def _get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _generate(api_key: str, prompt: str) -> str:
    """Gemini에 단일 텍스트 프롬프트를 전송하고 응답 문자열을 반환한다."""
    client   = _get_client(api_key)
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
    )
    return response.text


def _extract_json_block(text: str) -> str:
    """
    Gemini 응답에서 JSON 블록만 추출한다.
    마크다운 코드펜스(```json ... ```)가 있으면 그 안쪽을, 없으면 전체를 반환.
    """
    match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start != -1 and end > start:
        return text[start:end]
    return text.strip()


# ── 프롬프트 템플릿 ──────────────────────────────────────────────────

_SECTOR_ANALYSIS_PROMPT = textwrap.dedent("""
당신은 한국·미국 증시 전문 애널리스트입니다.
아래는 오늘({today}) 수집된 금융 리서치 보고서와 뉴스 헤드라인입니다.

--- 수집 데이터 시작 ---
{market_text}
--- 수집 데이터 끝 ---

위 내용을 분석하여 **현재 시장을 주도하는 Top 3 섹터**를 도출하고,
반드시 아래 JSON 형식으로만 응답하세요. JSON 이외의 텍스트는 절대 포함하지 마세요.

{{
  "analysis_date": "{today}",
  "top_sectors": [
    {{
      "rank": 1,
      "sector_name": "섹터명 (예: AI 데이터센터)",
      "sector_id":   "snake_case_영문 (예: ai_datacenter)",
      "market":      "KR | US | BOTH",
      "summary":     "왜 이 섹터가 주목받는지 3줄 이내 한국어 요약",
      "key_catalysts": ["촉매1", "촉매2", "촉매3"],
      "representative_stocks": [
        {{"ticker": "종목코드", "name": "종목명", "market": "KR|US"}}
      ]
    }}
  ]
}}
""").strip()


_VALUE_CHAIN_PROMPT = textwrap.dedent("""
당신은 월스트리트 최고 수준의 매크로 퀀트 애널리스트이자 글로벌 공급망(Supply Chain) 전략가입니다.
"{sector_name}" 테마의 밸류체인 네트워크를 아래 규칙에 따라 설계하십시오.

# 구조 설계 원칙 (엄수)
1. 나비효과 연쇄 작용: 노드들은 꼬리에 꼬리를 물어야 합니다.
   예시: [글로벌 환경규제] ➔ [친환경 선박 교체 사이클] ➔ [LNG 이중연료 추진선] ➔ [극저온 보냉재 소재] ➔ [피팅/밸브 기자재]
2. 방사형(Star) 구조 절대 금지: 중앙 노드 하나에 모든 서브 노드가 연결되는 구조를 엄격히 금지합니다.
3. Cross-Linking: 서브 노드들 간의 직접적인 교차 연결 엣지를 최소 10개 이상 반드시 생성하십시오.
   예시: 지정학 노드 → 원자재 노드 → 부품 노드, 정책 노드 → 수요 노드 등

# 노드 생성 규칙 (총 25~35개, 아래 5개 그룹 모두 포함)
- macro (level 3): 거시경제, 지정학적 분쟁, 정부 정책, 글로벌 규제 (예: 미중 패권경쟁, IRA 법안)
- upstream (level 3): 원자재, 에너지원, 기반 소재 (예: 구리, 셰일가스, 리튬)
- midstream (level 1 또는 2): 테마의 핵심 제조 밸류체인, 조립, 핵심 부품 — 메인 테마 노드는 level 1
- downstream (level 3): 최종 수요처, 인프라, 전방 산업 (예: AI 데이터센터, LNG 가스터빈)
- substitute (level 4): 대체재, 시장 리스크 요인, 경쟁 신기술 (예: 수소 파이프라인, SMR)

# 레벨 규칙
- level 1: 메인 테마 노드 정확히 1개 (group: "midstream")
- level 2: 핵심 밸류체인 5~8개 (group: "midstream")
- level 3: 전방/후방/매크로 노드 10~15개 (group: "macro" | "upstream" | "downstream")
- level 4: 대체기술 노드 4~6개 (group: "substitute")

# 엣지 타입 규칙 (type 값은 아래 4가지만 사용, 절대 다른 값 금지)
- "supply"   : 원자재·부품·기술의 공급 관계
- "demand"   : 수요·소비·채택 관계
- "influence": 정책·규제·거시경제의 영향 관계
- "substitute": 대체·경쟁 관계 (점선으로 시각화됨)
weight: 1~5 정수 (관계의 중요도)

# tooltip 작성 규칙 (3개 필드 + stocks 배열)
각 노드의 tooltip은 반드시 아래 4개 키를 포함하십시오:

1. summary (필수): 이 노드가 이 밸류체인에서 중요한 이유 — 인과관계 중심 1~2줄
2. market_trend (필수): 현재 시장 동향 및 기술 현황 — 구체적 수치, 최신 트렌드 포함, 2~4줄.
   줄바꿈(\\n)으로 구분되는 2~3개 불릿 포인트 형식 권장.
3. outlook (필수): 미래 전망 및 투자 관점 핵심 성장 포인트 — 2~4줄.
   줄바꿈(\\n)으로 구분되는 2~3개 불릿 포인트 형식 권장.
4. stocks: 국내(KR) 2~3개 + 글로벌(US) 2~3개를 함께 기입 (총 4~6개 목표).
   - 수혜 종목이 없는 노드(순수 정책·지정학 노드 등)는 빈 배열 []
   - KR 티커: KOSPI "XXXXXX.KS" / KOSDAQ "XXXXXX.KQ"
   - US 티커: 일반 티커 (예: ALB, LTHM, CATL 등 실제 상장 종목)
   - operating_margin: 최근 연간 영업이익률(%), 불명확하면 null

반드시 아래 JSON 구조만 출력하십시오 (마크다운 코드펜스 포함):

```json
{{
  "sector_id": "{sector_id}",
  "sector_name": "{sector_name}",
  "nodes": [
    {{
      "id": "고유한_영문_snake_case",
      "label": "노드명",
      "level": 1,
      "group": "midstream",
      "tooltip": {{
        "summary": "이 노드가 밸류체인에서 중요한 이유 (인과관계 중심 1~2줄)",
        "market_trend": "현재 시장 동향 (줄바꿈 불릿 형식 2~3개)\n예: 글로벌 수요 급증\n공급 과잉 우려",
        "outlook": "미래 전망 포인트 (줄바꿈 불릿 형식 2~3개)\n예: 기술 혁신 가속\n신규 플레이어 진입",
        "stocks": [
          {{"name": "국내업체명", "ticker": "000000.KS", "market": "KR", "operating_margin": 12.5}},
          {{"name": "국내업체명2", "ticker": "000000.KQ", "market": "KR", "operating_margin": 8.3}},
          {{"name": "Global Leader", "ticker": "TICK", "market": "US", "operating_margin": 22.1}},
          {{"name": "Global Major", "ticker": "TICK2", "market": "US", "operating_margin": 15.4}}
        ]
      }}
    }}
  ],
  "edges": [
    {{
      "from": "원인_node_id",
      "to": "결과_node_id",
      "type": "supply",
      "weight": 3
    }}
  ]
}}
```
""").strip()


# ── 공개 API ────────────────────────────────────────────────────────

def analyze_market_trends(market_text: str, api_key: str) -> dict:
    """
    수집된 시장 텍스트를 Gemini에 전달하여 Top 3 섹터 분석 결과를 반환한다.
    """
    today  = date.today().isoformat()
    prompt = _SECTOR_ANALYSIS_PROMPT.format(market_text=market_text, today=today)
    raw    = _generate(api_key, prompt)
    return json.loads(_extract_json_block(raw))


def generate_value_chain(sector_name: str, api_key: str, sector_id: str = "") -> dict:
    """
    섹터명을 받아 Gemini가 생성한 밸류체인 JSON dict를 반환한다.
    """
    if not sector_id:
        sector_id = re.sub(r"[^a-zA-Z0-9]", "_", sector_name).lower()
        sector_id = re.sub(r"_+", "_", sector_id).strip("_")

    today  = date.today().isoformat()
    prompt = _VALUE_CHAIN_PROMPT.format(
        sector_name=sector_name,
        sector_id=sector_id,
        today=today,
    )
    raw  = _generate(api_key, prompt)
    data = json.loads(_extract_json_block(raw))

    if "sector_id"   not in data: data["sector_id"]   = sector_id
    if "sector_name" not in data: data["sector_name"] = sector_name

    return data


_NEXT_WAVE_PROMPT = textwrap.dedent("""
당신은 월스트리트 헤지펀드 수석 애널리스트입니다. 대중보다 6~18개월 앞서 시장을 읽는 것이 전문입니다.
아래는 "{sector_name}" 테마의 밸류체인 구조입니다.

--- 밸류체인 노드 요약 ---
{chain_summary}
--- 끝 ---

당신의 임무: 이 테마가 현재 주목받고 있지만 **일반 개인 투자자들이 아직 인식하지 못한** 핵심 연관 섹터/업계를 발굴하세요.

[발굴 원칙]
1. 현재 테마의 성장에 구조적으로 필수적이지만 언론/증권사 리포트에서 덜 다뤄진 곳
2. 병목 현상·공급 부족으로 가격 급등 가능성 있는 소재·부품·인프라 섹터
3. 테마 성숙기에 접어들수록 더 부각될 업스트림/인프라 섹터
4. AI GPU 열풍 → 실제 수혜는 HBM·전력변압기·냉각 시스템처럼, 메인 테마 뒤에 숨은 필수재

반드시 아래 JSON 형식으로만 응답하세요 (마크다운 코드펜스 포함):

```json
{{
  "theme": "{sector_name}",
  "analysis_date": "{today}",
  "hidden_gems": [
    {{
      "rank": 1,
      "sector_name": "섹터/업계명 (구체적으로)",
      "category": "소재|부품|장비|인프라|에너지|소프트웨어|서비스",
      "why_unknown": "왜 아직 일반 투자자들이 인식 못 하는지 — 1~2줄로 핵심만",
      "relation_to_theme": "'{sector_name}' 테마와의 핵심 연결고리 — 인과관계 중심 1~2줄",
      "timing_catalyst": "언제, 어떤 계기로 대중에게 주목받게 될지 — 구체적 시점·이벤트",
      "strengths": ["강점1 (수치·근거 포함)", "강점2", "강점3"],
      "weaknesses": ["약점1", "약점2"],
      "risks": ["리스크1 — 구체적으로", "리스크2"],
      "representative_stocks": [
        {{
          "name": "종목명",
          "ticker": "000000.KS",
          "market": "KR",
          "why_this": "이 종목이 특히 수혜를 받는 구체적 이유"
        }},
        {{
          "name": "Global Co",
          "ticker": "TICK",
          "market": "US",
          "why_this": "이 종목이 특히 수혜를 받는 구체적 이유"
        }}
      ]
    }}
  ]
}}
```
총 3~4개의 hidden_gems를 발굴하세요. 중요도 순으로 rank를 매기세요.
""").strip()


def analyze_next_wave(sector_data: dict, api_key: str) -> dict:
    """
    밸류체인 데이터를 분석해 일반 투자자들이 아직 모르는 '다음 주도 섹터'를 발굴한다.
    """
    nodes_summary = [
        {
            "label": n["label"],
            "level": n.get("level"),
            "group": n.get("group"),
            "summary": n.get("tooltip", {}).get("summary", ""),
        }
        for n in sector_data.get("nodes", [])
    ]
    chain_summary = json.dumps(nodes_summary, ensure_ascii=False, indent=2)

    today  = date.today().isoformat()
    prompt = _NEXT_WAVE_PROMPT.format(
        sector_name=sector_data.get("sector_name", ""),
        chain_summary=chain_summary,
        today=today,
    )
    raw = _generate(api_key, prompt)
    return json.loads(_extract_json_block(raw))


def save_generated_sector(sector_data: dict, data_dir: str) -> str:
    """
    Gemini가 생성한 섹터 JSON을 data/value_chains/ 에 저장하고 파일 경로를 반환한다.
    validate_schema 통과 후 저장하여 잘못된 데이터 유입을 차단한다.
    """
    from modules.value_chain_data import validate_schema
    validate_schema(sector_data)

    path = os.path.join(data_dir, f"{sector_data['sector_id']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sector_data, f, ensure_ascii=False, indent=2)
    return path
