"""
데이터 레이어 — PyVis·Streamlit 미사용.
JSON 파일 읽기, 목록 조회, 스키마 검증만 담당.
"""

import json
from pathlib import Path

# data/value_chains/ 디렉토리 절대경로 (streamlit run 위치와 무관하게 동작)
_DATA_DIR = Path(__file__).parent.parent / "data" / "value_chains"

REQUIRED_NODE_KEYS = {"id", "label", "level", "group", "tooltip"}
REQUIRED_EDGE_KEYS = {"from", "to", "type", "weight"}


def load_sector(sector_id: str) -> dict:
    """sector_id에 해당하는 JSON 파일을 읽어 dict로 반환."""
    path = _DATA_DIR / f"{sector_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"섹터 파일 없음: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    validate_schema(data)
    return data


def list_sectors() -> list[dict]:
    """data/value_chains/ 내 JSON 파일을 스캔하여 [{id, name}] 목록 반환."""
    sectors = []
    if not _DATA_DIR.exists():
        return sectors
    for p in sorted(_DATA_DIR.glob("*.json")):
        try:
            with p.open(encoding="utf-8") as f:
                meta = json.load(f)
            sectors.append({
                "id":   meta.get("sector_id", p.stem),
                "name": meta.get("sector_name", p.stem),
            })
        except (json.JSONDecodeError, KeyError):
            # 파싱 불가 파일은 건너뜀
            continue
    return sectors


def get_nodes(sector_data: dict) -> list[dict]:
    return sector_data.get("nodes", [])


def get_edges(sector_data: dict) -> list[dict]:
    return sector_data.get("edges", [])


def validate_schema(sector_data: dict) -> bool:
    """필수 키 존재 여부 검사. Phase 2 Gemini 출력 보호용."""
    nodes = sector_data.get("nodes", [])
    edges = sector_data.get("edges", [])

    for node in nodes:
        missing = REQUIRED_NODE_KEYS - node.keys()
        if missing:
            raise ValueError(f"노드 '{node.get('id', '?')}' 누락 키: {missing}")

    for edge in edges:
        missing = REQUIRED_EDGE_KEYS - edge.keys()
        if missing:
            raise ValueError(f"엣지 '{edge.get('from')}→{edge.get('to')}' 누락 키: {missing}")

    return True
