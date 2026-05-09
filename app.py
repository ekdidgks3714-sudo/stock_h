"""
밸류체인 네트워크 대시보드
  - 인기 테마 20개 프리셋 버튼
  - 섹터 검색 → 즉시 시각화 (기존 섹터) 또는 Gemini 생성
  - 노드 클릭 → 관련 종목 패널 (네이버/Yahoo Finance 링크)
  - 다음 주도주 발굴 (AI 분석)
"""

import html as _html
import json
import os

import streamlit as st
import streamlit.components.v1 as components


def _e(text) -> str:
    """Gemini 텍스트를 HTML-safe하게 이스케이프한다."""
    return _html.escape(str(text)) if text else ""

from modules.value_chain_data import load_sector, list_sectors
from modules.network_viz import build_network_html

st.set_page_config(
    page_title="밸류체인 네트워크",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def check_password():
    if st.session_state.get("authenticated"):
        return
    st.markdown(
        "<h2 style='text-align:center;margin-top:80px'>🕸️ 밸류체인 리서치</h2>",
        unsafe_allow_html=True,
    )
    col = st.columns([1, 2, 1])[1]
    password = col.text_input("비밀번호", type="password", placeholder="비밀번호를 입력하세요")
    if col.button("입력", use_container_width=True, type="primary"):
        if password == st.secrets.get("APP_PASSWORD", ""):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            col.error("비밀번호가 틀렸습니다.")
    st.stop()


check_password()

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "value_chains")
_PRESET_PATH = os.path.join(os.path.dirname(__file__), "data", "preset_themes.json")

# ── 프리셋 테마 로드 ──────────────────────────────────────────────────
@st.cache_data
def load_preset_themes() -> list[dict]:
    if not os.path.exists(_PRESET_PATH):
        return []
    with open(_PRESET_PATH, encoding="utf-8") as f:
        return json.load(f)


# ── 세션 상태 초기화 ──────────────────────────────────────────────────
_defaults = {
    "sector_override_id": "",
    "flash_msg": None,
    "next_wave_results": None,
    "next_wave_sector_id": "",
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── 섹터 데이터 캐시 ──────────────────────────────────────────────────
@st.cache_data
def get_sector_data(sector_id: str) -> dict:
    return load_sector(sector_id)


# ════════════════════════════════════════════════════════════════════
# 사이드바
# ════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🕸️ 밸류체인 리서치")
    st.markdown("---")

    _secret = ""
    try:
        _secret = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass

    if _secret:
        gemini_api_key = _secret
        st.success("Gemini API 키 로드됨", icon="🔑")
    else:
        gemini_api_key = st.text_input(
            "Gemini API 키",
            type="password",
            placeholder="AIza…",
            help="새 섹터 생성 및 다음 주도주 분석 시 필요합니다.",
        )

    st.markdown("---")

    sectors      = list_sectors()
    sector_names = [s["name"] for s in sectors]
    sector_ids   = [s["id"]   for s in sectors]

    if not sectors:
        st.error("data/value_chains/ 에 JSON 파일이 없습니다.")
        st.stop()

    override_id = st.session_state["sector_override_id"]
    default_idx = sector_ids.index(override_id) if override_id in sector_ids else 0

    selected_name = st.selectbox("섹터 선택", sector_names, index=default_idx)
    selected_id   = sector_ids[sector_names.index(selected_name)]

    st.markdown("---")
    show_level3  = st.checkbox("🔍 전방/후방/매크로 (Level 3) 표시", value=True)
    graph_height = st.slider("그래프 높이 (px)", 500, 1000, 750, step=50)

    st.markdown("---")
    st.caption("💡 노드 클릭 → 종목 패널")
    st.caption("🖱️ 드래그·스크롤로 탐색")
    st.caption("📌 Ctrl+클릭 다중 선택")


# ════════════════════════════════════════════════════════════════════
# 인기 테마 20개 프리셋
# ════════════════════════════════════════════════════════════════════
preset_themes = load_preset_themes()

if preset_themes:
    st.markdown(
        "<h4 style='margin-bottom:10px;color:#ccc'>🏷️ 인기 테마</h4>",
        unsafe_allow_html=True,
    )

    existing_ids = set(sector_ids)
    cols_per_row = 5
    rows = [preset_themes[i:i+cols_per_row] for i in range(0, len(preset_themes), cols_per_row)]

    for row in rows:
        grid_cols = st.columns(cols_per_row)
        for col, theme in zip(grid_cols, row):
            has_data = theme["id"] in existing_ids
            badge = ""
            label_html = (
                f"<div style='text-align:center;line-height:1.3'>"
                f"<div style='font-size:20px'>{theme['emoji']}</div>"
                f"<div style='font-size:11px;font-weight:600;color:#eee'>{theme['name']}</div>"
                f"<div style='font-size:9px;color:#888'>{theme['description']}</div>"
                f"</div>"
            )
            border_color = "#4ECDC4" if has_data else "#444"
            bg_color     = "#0f2b2b" if has_data else "#1a1a1a"

            with col:
                st.markdown(
                    f"<div style='border:1px solid {border_color};border-radius:10px;"
                    f"background:{bg_color};padding:8px 4px;margin-bottom:4px;"
                    f"text-align:center;cursor:pointer'>"
                    f"<div style='font-size:20px'>{theme['emoji']}</div>"
                    f"<div style='font-size:11px;font-weight:600;color:#eee'>{theme['name']}</div>"
                    f"<div style='font-size:9px;color:#888'>{theme['description']}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    "바로보기" if has_data else "생성",
                    key=f"preset_{theme['id']}",
                    use_container_width=True,
                    type="primary" if has_data else "secondary",
                ):
                    if has_data:
                        st.session_state["sector_override_id"] = theme["id"]
                        st.session_state["flash_msg"] = ("success", f"'{theme['name']}' 테마를 불러왔습니다.")
                        st.session_state["next_wave_results"] = None
                        st.rerun()
                    elif gemini_api_key:
                        with st.spinner(f"'{theme['name']}' 밸류체인 생성 중… (30~60초)"):
                            from modules.gemini_analyzer import generate_value_chain, save_generated_sector
                            try:
                                chain_data = generate_value_chain(theme["name"], gemini_api_key, theme["id"])
                                save_generated_sector(chain_data, DATA_DIR)
                                get_sector_data.clear()
                                load_preset_themes.clear()
                                st.session_state["sector_override_id"] = theme["id"]
                                st.session_state["next_wave_results"] = None
                                st.session_state["flash_msg"] = ("success", f"'{theme['name']}' 밸류체인 생성 완료!")
                                st.rerun()
                            except Exception as e:
                                st.error(f"생성 오류: {e}")
                    else:
                        st.warning("사이드바에서 Gemini API 키를 입력하세요.")

    st.markdown("---")


# ════════════════════════════════════════════════════════════════════
# 메인 — 검색 바
# ════════════════════════════════════════════════════════════════════
sc1, sc2, sc3 = st.columns([5, 1, 1])
search_query = sc1.text_input(
    "search",
    placeholder="섹터 검색 — 예: 조선, 2차전지, 방산, AI 데이터센터",
    label_visibility="collapsed",
)
search_btn = sc2.button("🔍 검색", use_container_width=True, type="primary")
gen_btn    = sc3.button("✨ 생성", use_container_width=True,
                        help="검색어로 Gemini가 새 밸류체인을 생성합니다")

if (search_btn or gen_btn) and search_query.strip():
    query   = search_query.strip()
    _names  = [s["name"] for s in sectors]
    _ids    = [s["id"]   for s in sectors]
    matched = next((i for i, n in enumerate(_names) if query.lower() in n.lower()), None)

    if matched is not None and not gen_btn:
        st.session_state["sector_override_id"] = _ids[matched]
        st.session_state["flash_msg"] = ("success", f"'{_names[matched]}' 섹터를 불러왔습니다.")
        st.session_state["next_wave_results"] = None
        st.rerun()
    elif gemini_api_key:
        with st.spinner(f"Gemini가 '{query}' 밸류체인을 생성하는 중… (30~60초)"):
            from modules.gemini_analyzer import generate_value_chain, save_generated_sector
            try:
                chain_data = generate_value_chain(query, gemini_api_key)
                save_generated_sector(chain_data, DATA_DIR)
                get_sector_data.clear()
                st.session_state["sector_override_id"] = chain_data["sector_id"]
                st.session_state["next_wave_results"] = None
                node_c = len(chain_data.get("nodes", []))
                edge_c = len(chain_data.get("edges", []))
                st.session_state["flash_msg"] = (
                    "success",
                    f"'{query}' 밸류체인 생성 완료! (노드 {node_c}개 · 엣지 {edge_c}개)",
                )
                st.rerun()
            except json.JSONDecodeError as e:
                st.error(f"JSON 파싱 오류: {e}")
            except ValueError as e:
                st.error(f"스키마 검증 실패: {e}")
            except Exception as e:
                st.error(f"생성 오류: {e}")
    else:
        st.warning("사이드바에서 **Gemini API 키**를 입력하면 새 섹터를 자동 생성할 수 있습니다.")

if st.session_state["flash_msg"]:
    lvl, msg = st.session_state["flash_msg"]
    (st.success if lvl == "success" else st.error)(msg)
    st.session_state["flash_msg"] = None


# ════════════════════════════════════════════════════════════════════
# 메인 — 네트워크 그래프
# ════════════════════════════════════════════════════════════════════
try:
    sector_data = get_sector_data(selected_id)
except Exception as e:
    st.error(f"섹터 데이터 로드 실패: {e}")
    st.stop()

node_c = len(sector_data.get("nodes", []))
edge_c = len(sector_data.get("edges", []))

st.markdown(f"## {selected_name}")
st.caption(
    f"노드 **{node_c}개** · 엣지 **{edge_c}개** "
    "— 노드를 클릭하면 우측 패널에 상세 정보와 관련 종목이 표시됩니다"
)

html_content = build_network_html(
    sector_data,
    show_level3=show_level3,
    height=f"{graph_height}px",
)
components.html(html_content, height=graph_height + 20, scrolling=False)


# ════════════════════════════════════════════════════════════════════
# 범례 (컴팩트 9열)
# ════════════════════════════════════════════════════════════════════
st.markdown("---")
cols = st.columns(9)

_GROUP_LEGEND = [
    ("#FFB347", "Macro",      "거시·정책·규제"),
    ("#6BCF7F", "Upstream",   "원자재·소재"),
    ("#4ECDC4", "Midstream",  "핵심 제조·부품"),
    ("#B39DDB", "Downstream", "수요처·인프라"),
    ("#F38181", "Substitute", "대체기술·리스크"),
]
_EDGE_LEGEND = [
    ("#4ECDC4", "━", "supply",     "공급"),
    ("#6BCF7F", "━", "demand",     "수요"),
    ("#FFB347", "━", "influence",  "영향"),
    ("#E63946", "┅", "substitute", "대체"),
]

for i, (color, name, sub) in enumerate(_GROUP_LEGEND):
    cols[i].markdown(
        f"<div style='text-align:center;padding:7px 4px;border-radius:8px;"
        f"background:{color}15;border:1px solid {color}50'>"
        f"<span style='color:{color};font-size:15px'>●</span> "
        f"<b style='font-size:11px'>{name}</b><br>"
        f"<small style='color:#777;font-size:10px'>{sub}</small></div>",
        unsafe_allow_html=True,
    )

for i, (color, dash, etype, label) in enumerate(_EDGE_LEGEND):
    cols[5 + i].markdown(
        f"<div style='text-align:center;padding:7px 4px;border-radius:8px;"
        f"background:#ffffff08;border:1px solid #ffffff15'>"
        f"<span style='color:{color};font-size:17px;font-weight:900'>{dash}</span> "
        f"<b style='font-size:11px;color:{color}'>{etype}</b><br>"
        f"<small style='color:#777;font-size:10px'>{label}</small></div>",
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════
# 다음 주도주 발굴 섹션
# ════════════════════════════════════════════════════════════════════
st.markdown("---")

_CATEGORY_COLORS = {
    "소재":      "#FFB347",
    "부품":      "#4ECDC4",
    "장비":      "#6BCF7F",
    "인프라":    "#B39DDB",
    "에너지":    "#F9C74F",
    "소프트웨어": "#90E0EF",
    "서비스":    "#F38181",
}

nw_header_col, nw_btn_col = st.columns([4, 1])
nw_header_col.markdown(
    "<h3 style='margin:0;padding-top:4px'>🔍 다음 주도주 발굴 <span style='font-size:13px;color:#888;font-weight:400'>— 일반 투자자가 아직 모르는 핵심 섹터</span></h3>",
    unsafe_allow_html=True,
)

run_analysis = nw_btn_col.button(
    "✨ AI 분석 실행",
    use_container_width=True,
    type="primary",
    disabled=not gemini_api_key,
    help="Gemini가 현재 밸류체인에서 아직 대중에게 알려지지 않은 핵심 섹터를 발굴합니다." if gemini_api_key else "사이드바에서 Gemini API 키를 입력하세요.",
)

if run_analysis:
    if gemini_api_key:
        with st.spinner(f"'{selected_name}' 밸류체인에서 숨겨진 섹터를 분석 중… (20~40초)"):
            from modules.gemini_analyzer import analyze_next_wave
            try:
                result = analyze_next_wave(sector_data, gemini_api_key)
                st.session_state["next_wave_results"]   = result
                st.session_state["next_wave_sector_id"] = selected_id
            except Exception as e:
                st.error(f"분석 오류: {e}")

# 다른 섹터로 전환 시 이전 결과 클리어
if st.session_state.get("next_wave_sector_id") != selected_id:
    st.session_state["next_wave_results"]   = None
    st.session_state["next_wave_sector_id"] = selected_id

nw_data = st.session_state.get("next_wave_results")

if not nw_data:
    st.markdown(
        "<div style='background:#111;border:1px dashed #333;border-radius:12px;"
        "padding:32px;text-align:center;color:#555'>"
        "<div style='font-size:36px;margin-bottom:8px'>🔍</div>"
        "<div style='font-size:14px'>AI 분석 실행 버튼을 누르면<br>"
        "현재 밸류체인에서 <b style='color:#4ECDC4'>일반 투자자가 아직 모르는 핵심 섹터</b>를 발굴합니다</div>"
        "<div style='font-size:12px;color:#444;margin-top:12px'>"
        "예: AI GPU 열풍 → HBM·전력변압기·냉각 시스템이 실제로 폭등</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if not gemini_api_key:
        st.info("사이드바에서 Gemini API 키를 입력하면 분석이 활성화됩니다.")
else:
    gems = nw_data.get("hidden_gems", [])
    st.caption(f"분석 기준일: {nw_data.get('analysis_date', '')} · {len(gems)}개 섹터 발굴")

    for i in range(0, len(gems), 2):
        card_cols = st.columns(2)
        for col, gem in zip(card_cols, gems[i:i+2]):
            cat        = gem.get("category", "")
            cat_color  = _CATEGORY_COLORS.get(cat, "#888")
            stocks     = gem.get("representative_stocks", [])
            strengths  = gem.get("strengths", [])
            weaknesses = gem.get("weaknesses", [])
            risks      = gem.get("risks", [])

            # 종목 링크 생성
            stock_links = []
            for s in stocks:
                ticker = s.get("ticker", "")
                mkt    = s.get("market", "")
                sname  = _e(s.get("name", ""))
                why    = _e(s.get("why_this", ""))
                if mkt == "KR":
                    code = ticker.split(".")[0]
                    url  = f"https://finance.naver.com/item/main.naver?code={code}"
                else:
                    url = f"https://finance.yahoo.com/quote/{_e(ticker)}"
                stock_links.append(
                    f"<a href='{url}' target='_blank' style='color:#4ECDC4;text-decoration:none'>"
                    f"<b>{sname}</b> ({_e(ticker)})</a>"
                    f"<span style='color:#888;font-size:11px'> — {why}</span>"
                )

            strengths_html  = "".join(f"<li>{_e(s)}</li>" for s in strengths)
            weaknesses_html = "".join(f"<li style='color:#F38181'>{_e(w)}</li>" for w in weaknesses)
            risks_html = "".join(
                "<div style='background:#2a1010;border-left:3px solid #E63946;"
                "padding:4px 8px;margin:3px 0;border-radius:4px;font-size:12px;color:#ccc'>"
                f"⚠️ {_e(r)}</div>"
                for r in risks
            )
            stocks_html     = "<br>".join(stock_links)
            no_stock_html   = "<span style='color:#555'>해당 종목 없음</span>"

            # HTML을 들여쓰기 없이 한 줄씩 조립 (Markdown 코드블록 오인식 방지)
            card_parts = [
                "<div style='background:#141414;border:1px solid #2a2a2a;border-radius:14px;padding:18px;margin-bottom:12px'>",
                # 헤더
                "<div style='display:flex;align-items:center;gap:10px;margin-bottom:12px'>",
                f"<span style='background:#1a1a1a;color:#FFD700;font-size:18px;font-weight:900;width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;border:2px solid #FFD700'>{_e(gem.get('rank',''))}</span>",
                "<div>",
                f"<div style='font-size:16px;font-weight:700;color:#fff'>{_e(gem.get('sector_name',''))}</div>",
                f"<span style='background:{cat_color}22;color:{cat_color};border:1px solid {cat_color}55;border-radius:20px;padding:1px 10px;font-size:11px'>{_e(cat)}</span>",
                "</div></div>",
                # 왜 모르는가
                "<div style='background:#1a1f1a;border-left:3px solid #4ECDC4;padding:8px 12px;border-radius:6px;margin-bottom:10px'>",
                "<div style='font-size:10px;color:#4ECDC4;font-weight:600;margin-bottom:3px'>💡 왜 아직 모르는가</div>",
                f"<div style='font-size:12px;color:#ccc'>{_e(gem.get('why_unknown',''))}</div>",
                "</div>",
                # 연결고리
                "<div style='background:#1a1a2a;border-left:3px solid #B39DDB;padding:8px 12px;border-radius:6px;margin-bottom:10px'>",
                "<div style='font-size:10px;color:#B39DDB;font-weight:600;margin-bottom:3px'>🔗 현재 테마와의 연결고리</div>",
                f"<div style='font-size:12px;color:#ccc'>{_e(gem.get('relation_to_theme',''))}</div>",
                "</div>",
                # 타이밍
                "<div style='background:#1a2a1a;border-left:3px solid #6BCF7F;padding:8px 12px;border-radius:6px;margin-bottom:10px'>",
                "<div style='font-size:10px;color:#6BCF7F;font-weight:600;margin-bottom:3px'>⏰ 주목받을 시점·트리거</div>",
                f"<div style='font-size:12px;color:#ccc'>{_e(gem.get('timing_catalyst',''))}</div>",
                "</div>",
                # 강점/약점
                "<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px'>",
                "<div>",
                "<div style='font-size:10px;color:#6BCF7F;font-weight:600;margin-bottom:4px'>✅ 강점</div>",
                f"<ul style='margin:0;padding-left:16px;font-size:11px;color:#ccc'>{strengths_html}</ul>",
                "</div>",
                "<div>",
                "<div style='font-size:10px;color:#F38181;font-weight:600;margin-bottom:4px'>⚡ 약점</div>",
                f"<ul style='margin:0;padding-left:16px;font-size:11px;color:#ccc'>{weaknesses_html}</ul>",
                "</div>",
                "</div>",
                # 대표 종목
                "<div style='margin-bottom:10px'>",
                "<div style='font-size:10px;color:#FFB347;font-weight:600;margin-bottom:4px'>📈 대표 종목</div>",
                f"<div style='font-size:12px;line-height:1.8'>{stocks_html or no_stock_html}</div>",
                "</div>",
                # 리스크
                "<div>",
                "<div style='font-size:10px;color:#E63946;font-weight:600;margin-bottom:4px'>🚨 리스크</div>",
                risks_html,
                "</div>",
                "</div>",
            ]
            with col:
                st.markdown("".join(card_parts), unsafe_allow_html=True)
