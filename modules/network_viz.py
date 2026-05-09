"""
시각화 레이어 — Streamlit 미사용.
PyVis Network 객체를 구성하고 완전한 HTML 문자열을 반환한다.
"""

import json
import math
import random
import re

from pyvis.network import Network

# ── 레벨별 크기/형태 설정 (색상은 GROUP_COLORS에서 오버라이드) ──────
LEVEL_CONFIG = {
    1: {"color": "#FF6B35", "border": "#CC4A10", "size": 58, "shape": "dot",      "font_size": 20},
    2: {"color": "#4ECDC4", "border": "#2BA8A0", "size": 36, "shape": "dot",      "font_size": 15},
    3: {"color": "#95E1D3", "border": "#5BBFB0", "size": 24, "shape": "diamond",  "font_size": 12},
    4: {"color": "#F38181", "border": "#C05555", "size": 24, "shape": "triangle", "font_size": 12},
}

# ── 그룹별 색상 ──────────────────────────────────────────────────────
GROUP_COLORS = {
    "macro":      {"background": "#FFB347", "border": "#C07A10"},
    "upstream":   {"background": "#6BCF7F", "border": "#3A9E4F"},
    "midstream":  {"background": "#4ECDC4", "border": "#2BA8A0"},
    "downstream": {"background": "#B39DDB", "border": "#7B6BA8"},
    "substitute": {"background": "#F38181", "border": "#C05555"},
    # 레거시 호환
    "sector":     {"background": "#FF6B35", "border": "#CC4A10"},
    "core":       {"background": "#4ECDC4", "border": "#2BA8A0"},
    "material":   {"background": "#95E1D3", "border": "#5BBFB0"},
}

_GROUP_LABELS = {
    "macro":      "거시/정책",
    "upstream":   "원자재/소재",
    "midstream":  "핵심 제조",
    "downstream": "수요처/인프라",
    "substitute": "대체기술",
    "sector":     "메인 섹터",
    "core":       "핵심 산업",
    "material":   "부품/소재",
}

# ── 엣지 타입별 색상 ────────────────────────────────────────────────
_EDGE_COLORS = {
    "supply":     "#4ECDC4",
    "demand":     "#6BCF7F",
    "influence":  "#FFB347",
    "substitute": "#E63946",
    "regular":    "#A8DADC",
}

_FONT_LINK = (
    '<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR'
    ':wght@400;700&display=swap" rel="stylesheet">'
)


# ════════════════════════════════════════════════════════════════════
# 요구사항 3: 물리 엔진 / 레이아웃 고도화
# ════════════════════════════════════════════════════════════════════
def _build_physics_options(node_count: int) -> str:
    """
    노드 수에 따라 물리 파라미터를 동적으로 조정한다.
    - 강한 반발력(gravity)으로 노드 겹침 방지
    - avoidOverlap:1 로 충돌 감지 활성화
    - cubicBezier 곡선으로 엣지 가독성 향상
    - strokeWidth/strokeColor 로 라벨 배경 처리
    """
    if node_count <= 15:
        gravity, spring_len, spring_k, iterations = -18000, 260, 0.020, 350
    elif node_count <= 25:
        gravity, spring_len, spring_k, iterations = -32000, 320, 0.016, 550
    else:
        gravity, spring_len, spring_k, iterations = -52000, 390, 0.013, 800

    opts = {
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": gravity,
                "centralGravity":        0.04,
                "springLength":          spring_len,
                "springConstant":        spring_k,
                "damping":               0.14,
                "avoidOverlap":          1.0,      # 노드 겹침 방지
            },
            "stabilization": {
                "enabled":        True,
                "iterations":     iterations,
                "updateInterval": 10,
                "fit":            True,             # 안정화 후 자동 fit
            },
            "minVelocity": 0.75,
        },
        "interaction": {
            "hover":            True,
            "tooltipDelay":     80,
            "hideEdgesOnDrag":  True,
            "navigationButtons": True,
            "keyboard":         True,
            "multiselect":      True,
            "zoomView":         True,
        },
        "edges": {
            "smooth": {                             # Bezier 곡선으로 교차 엣지 가독성 향상
                "enabled":       True,
                "type":          "cubicBezier",
                "forceDirection": "none",
                "roundness":     0.45,
            },
            "shadow": {"enabled": True, "color": "rgba(0,0,0,0.2)", "size": 5},
            "selectionWidth": 3,
        },
        "nodes": {
            "font": {
                "face":        "Noto Sans KR, sans-serif",
                "strokeWidth": 4,                   # 라벨 텍스트 외곽선 → 배경과 대비
                "strokeColor": "#12122A",
            },
            "shadow": {
                "enabled": True,
                "color":   "rgba(0,0,0,0.45)",
                "size":    12,
                "x": 2, "y": 3,
            },
            "scaling": {"label": {"enabled": True, "min": 10, "max": 22}},
        },
    }
    return json.dumps(opts)


# ── Hover 툴팁 — plain text (클릭 패널에서 상세 정보 제공) ──────────
def _build_tooltip_text(tooltip: dict) -> str:
    summary = tooltip.get("summary") or tooltip.get("description", "")
    if not summary:
        return ""
    return summary[:120] + ("…" if len(summary) > 120 else "")


def _add_edge(net: Network, edge: dict) -> None:
    etype  = edge.get("type", "regular")
    is_sub = etype == "substitute"
    color  = _EDGE_COLORS.get(etype, _EDGE_COLORS["regular"])
    net.add_edge(
        source=edge["from"],
        to=edge["to"],
        title=edge.get("label") or "",
        color=color,
        width=edge.get("weight", 2) * 1.5,
        dashes=is_sub,
        arrows="to",
    )


def _inject_korean_font(html: str) -> str:
    return html.replace("<head>", f"<head>{_FONT_LINK}", 1)


# ════════════════════════════════════════════════════════════════════
# 요구사항 1 + 2: 클릭 패널 — 종목 국내/해외 구분 + 상세 설명
# ════════════════════════════════════════════════════════════════════
def _inject_click_panel(html: str, sector_data: dict) -> str:
    """
    노드 클릭 시 우측에 별도 패널을 표시한다.
    PyVis가 생성한 #mynetwork div를 직접 찾아 flex 래퍼로 감싸고
    300px 고정 우측 패널을 나란히 배치한다.

    핵심 전략: 헬퍼 함수를 <head>에 먼저 정의하고,
    drawGraph() 안의 vis.Network 생성 직후에 클릭 핸들러를 삽입한다.
    polling이나 window.network 접근 불필요.
    """
    node_info: dict = {}
    for node in sector_data.get("nodes", []):
        tip    = node.get("tooltip", {})
        label  = node.get("label", "").replace("\\n", " ").replace("\n", " ")
        stocks = tip.get("stocks", [])
        node_info[node["id"]] = {
            "label":        label,
            "group":        node.get("group", ""),
            "summary":      tip.get("summary") or tip.get("description", ""),
            "market_trend": tip.get("market_trend", ""),
            "outlook":      tip.get("outlook", ""),
            "stocks_kr":    [s for s in stocks if s.get("market") in ("KR", "KS", "KQ")],
            "stocks_us":    [s for s in stocks if s.get("market") not in ("KR", "KS", "KQ") and s.get("ticker")],
        }

    gc_js = json.dumps({k: v["background"] for k, v in GROUP_COLORS.items()})
    gl_js = json.dumps(_GROUP_LABELS)
    ni_js = json.dumps(node_info, ensure_ascii=False)

    # ── PyVis의 #mynetwork div에서 height 값 추출 ─────────────────────
    h_match = re.search(r'id="mynetwork"[^>]*height:\s*(\d+px)', html)
    net_height = h_match.group(1) if h_match else "700px"

    # ── #mynetwork 래퍼 교체 ──────────────────────────────────────────
    panel_div = f"""<div id="_side" style="
      width:300px;flex-shrink:0;height:{net_height};
      background:#0D0D20;border-left:1px solid #4ECDC433;
      display:flex;flex-direction:column;
      font-family:'Noto Sans KR',sans-serif;overflow:hidden;
    ">
      <div style="padding:11px 13px 10px;border-bottom:1px solid #4ECDC422;
        display:flex;align-items:center;justify-content:space-between;
        background:#0D0D20;flex-shrink:0">
        <span id="_np_badge" style="padding:3px 9px;border-radius:20px;font-size:10px;
          font-weight:700;letter-spacing:.6px;color:#4ECDC4;background:#4ECDC422;
          border:1px solid #4ECDC455">종목 분석</span>
        <span id="_np_hint" style="font-size:10px;color:#4a6a7a">노드를 클릭하세요</span>
      </div>
      <div id="_side_scroll" style="flex:1;overflow-y:auto;padding:14px 13px 18px">
        <style>
          #_side_scroll::-webkit-scrollbar{{width:3px}}
          #_side_scroll::-webkit-scrollbar-thumb{{background:#4ECDC455;border-radius:3px}}
          ._s{{font-size:10px;font-weight:700;color:#5BB8C0;letter-spacing:.7px;
            margin:14px 0 7px;display:flex;align-items:center;gap:6px}}
          ._s::after{{content:'';flex:1;height:1px;background:#ffffff0f}}
        </style>
        <div id="_ph" style="display:flex;flex-direction:column;align-items:center;
          justify-content:center;min-height:200px;color:#2a4a6a;text-align:center;
          padding:30px 20px;gap:14px">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none"
            stroke="#4ECDC4" stroke-width="1" opacity=".25">
            <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
          </svg>
          <div style="font-size:12.5px;line-height:1.8">
            노드를 클릭하면<br>상세 정보와<br>관련 종목이 표시됩니다
          </div>
        </div>
        <div id="_nd" style="display:none">
          <h3 id="_np_label" style="margin:0 0 10px;color:#FFD700;font-size:14px;
            line-height:1.5;word-break:keep-all;font-weight:700"></h3>
          <div id="_np_summary" style="font-size:11.5px;line-height:1.8;color:#aac0c0;
            background:#ffffff08;border-radius:8px;padding:9px 11px;
            border-left:2px solid #4ECDC488;margin-bottom:2px"></div>
          <div id="_w_trend">
            <div class="_s">📊 시장 동향 &amp; 기술 현황</div>
            <div id="_np_trend" style="font-size:11.5px;line-height:1.8;color:#aab8b8"></div>
          </div>
          <div id="_w_outlook">
            <div class="_s">🔭 미래 전망 &amp; 성장 포인트</div>
            <div id="_np_outlook" style="font-size:11.5px;line-height:1.8;color:#aab8b8"></div>
          </div>
          <div id="_w_kr">
            <div class="_s">🇰🇷 국내 주요 종목</div>
            <div id="_np_kr"></div>
          </div>
          <div id="_w_us">
            <div class="_s">🌐 글로벌 주요 종목</div>
            <div id="_np_us"></div>
          </div>
        </div>
      </div>
    </div>"""

    def _wrap_net(_m):
        return (
            f'<div style="display:flex;flex-direction:row;width:100%;'
            f'height:{net_height};overflow:hidden;background:#12122A">'
            f'<div id="mynetwork" style="flex:1 1 0%;min-width:0;'
            f'height:{net_height};background:#12122A;position:relative"></div>'
            f'{panel_div}'
            f'</div>'
        )

    html = re.sub(r'<div id="mynetwork"[^>]+></div>', _wrap_net, html, count=1)

    # ── 전체 JavaScript 로직: </body> 직전에 삽입 ──────────────────────
    # vis.js on('click') 대신 두 가지 방식 병행:
    #   1) network.on('click') — vis.js 내부 이벤트
    #   2) canvas mouseup — DOM 레벨 이벤트로 백업
    # 둘 중 하나라도 성공하면 패널이 채워진다.
    script = f"""<script>
(function(){{
var NI={ni_js};
var GC={gc_js};
var GL={gl_js};

function fmt(t){{
  if(!t)return'';
  var lines=t.split(/[\\n]/).map(function(l){{return l.replace(/^[\\s\\-\\u2022*]+/,'').trim();}}).filter(Boolean);
  if(lines.length<2)return'<p style="margin:0;line-height:1.8">'+t+'</p>';
  return'<ul style="margin:0;padding:0;list-style:none">'+lines.map(function(l){{
    return'<li style="display:flex;gap:6px;margin-bottom:5px">'
      +'<span style="color:#4ECDC4;flex-shrink:0;margin-top:3px;font-size:10px">&#9656;</span>'
      +'<span>'+l+'</span></li>';
  }}).join('')+'</ul>';
}}

function renderStocks(list,elId){{
  var el=document.getElementById(elId);if(!el)return;
  if(!list||!list.length){{el.innerHTML='<p style="color:#4a6a7a;font-size:11px;margin:0">정보 없음</p>';return;}}
  el.innerHTML=list.map(function(s){{
    var m=s.operating_margin!=null?s.operating_margin.toFixed(1)+'%':'&#8212;';
    var mc=(s.operating_margin!=null&&s.operating_margin>=0)?'#4ECDC4':'#F38181';
    var mkt=s.market||'';
    var tc=(s.ticker||'').replace(/\\.[A-Z]+$/,'');
    var url=(mkt==='KR'||mkt==='KS'||mkt==='KQ')
      ?'https://finance.naver.com/item/main.naver?code='+tc
      :'https://finance.yahoo.com/quote/'+(s.ticker||'');
    return'<a href="'+url+'" target="_blank" rel="noopener" style="display:flex;'
      +'justify-content:space-between;align-items:center;text-decoration:none;'
      +'background:#0a1520;border-radius:8px;padding:8px 10px;margin-bottom:5px;'
      +'border:1px solid #1a2a3a">'
      +'<span><b style="color:#dde8e8;font-size:12.5px;display:block">'+s.name+'</b>'
      +'<span style="color:#4a6a8a;font-size:10.5px">'+s.ticker+'</span></span>'
      +'<span style="text-align:right;flex-shrink:0;margin-left:8px">'
      +'<span style="color:'+mc+';font-weight:700;font-size:12.5px;display:block">'+m+'</span>'
      +'<span style="color:#4a6080;font-size:9.5px">&#8203;영업이익률</span>'
      +'</span></a>';
  }}).join('');
}}

function showEl(id,v){{var el=document.getElementById(id);if(el)el.style.display=v?'block':'none';}}
function setHint(msg){{var el=document.getElementById('_np_hint');if(el)el.textContent=msg;}}

function showPanel(nid){{
  var d=NI[String(nid)];
  if(!d){{setHint('ID?:'+String(nid));return;}}
  var gc=GC[d.group]||'#4ECDC4';
  var b=document.getElementById('_np_badge');
  if(b){{
    b.textContent=GL[d.group]||d.group||'정보';
    b.style.cssText='padding:3px 9px;border-radius:20px;font-size:10px;font-weight:700;'
      +'letter-spacing:.6px;background:'+gc+'22;color:'+gc+';border:1px solid '+gc+'44';
  }}
  var h=document.getElementById('_np_hint');if(h)h.style.display='none';
  var lbl=document.getElementById('_np_label');if(lbl)lbl.textContent=d.label;
  var smr=document.getElementById('_np_summary');if(smr)smr.innerHTML=fmt(d.summary||'');
  var tr=document.getElementById('_np_trend');if(tr)tr.innerHTML=fmt(d.market_trend||'');
  showEl('_w_trend',!!(d.market_trend));
  var ol=document.getElementById('_np_outlook');if(ol)ol.innerHTML=fmt(d.outlook||'');
  showEl('_w_outlook',!!(d.outlook));
  renderStocks(d.stocks_kr,'_np_kr');
  showEl('_w_kr',!!(d.stocks_kr&&d.stocks_kr.length));
  renderStocks(d.stocks_us,'_np_us');
  showEl('_w_us',!!(d.stocks_us&&d.stocks_us.length));
  showEl('_ph',false);showEl('_nd',true);
  var sc=document.getElementById('_side_scroll');if(sc)sc.scrollTop=0;
}}

function hidePanel(){{
  showEl('_ph',true);showEl('_nd',false);
  var b=document.getElementById('_np_badge');
  if(b){{b.textContent='종목 분석';b.style.cssText='padding:3px 9px;border-radius:20px;'
    +'font-size:10px;font-weight:700;letter-spacing:.6px;color:#4ECDC4;'
    +'background:#4ECDC422;border:1px solid #4ECDC455';}}
  var h=document.getElementById('_np_hint');
  if(h){{h.style.display='';h.textContent='노드를 클릭하세요';}}
}}

/* ── 방법 A: vis.js network.on('click') ──────────────────────────── */
function attachVisClick(net){{
  net.on('click',function(p){{
    if(p.nodes&&p.nodes.length>0){{showPanel(p.nodes[0]);}}
    else{{hidePanel();}}
  }});
  setHint('준비됨');
}}

/* ── 방법 B: canvas mouseup + getNodeAt() — vis.js 이벤트 백업 ───── */
function attachCanvasClick(net){{
  var canvas=document.querySelector('#mynetwork canvas');
  if(!canvas)return;
  canvas.addEventListener('mouseup',function(e){{
    if(e.button!==0)return;
    var r=canvas.getBoundingClientRect();
    var pos={{x:e.clientX-r.left,y:e.clientY-r.top}};
    var nid=net.getNodeAt(pos);
    if(nid!==undefined&&nid!==null){{showPanel(nid);}}
    else{{hidePanel();}}
  }});
}}

/* ── 폴링: network 객체가 생성될 때까지 대기 ─────────────────────── */
var _poll=0;
function waitAndAttach(){{
  var net=window.network;
  if(net&&typeof net.on==='function'){{
    attachVisClick(net);
    attachCanvasClick(net);
    return;
  }}
  if(++_poll<100)setTimeout(waitAndAttach,100);
  else setHint('초기화 실패');
}}
waitAndAttach();
}})();
</script>"""

    # window._visNet도 대비해서 삽입 (window.network와 동일하게 보장)
    html = html.replace(
        "network = new vis.Network(container, data, options);",
        "network = new vis.Network(container, data, options); window._visNet = network;",
        1,
    )
    return html.replace("</body>", script + "</body>")


# ════════════════════════════════════════════════════════════════════
# 공개 API
# ════════════════════════════════════════════════════════════════════
def build_network_html(
    sector_data: dict,
    show_level3: bool = True,
    height: str = "700px",
) -> str:
    """
    sector_data(JSON dict)를 받아 PyVis 네트워크 HTML 문자열을 반환한다.
    - 그룹 기반 색상, 물리 엔진 고도화, 클릭 패널 포함
    """
    visible_nodes = [
        n for n in sector_data.get("nodes", [])
        if not (n["level"] == 3 and not show_level3)
    ]
    physics_opts = _build_physics_options(len(visible_nodes))

    net = Network(
        height=height,
        width="100%",
        bgcolor="#12122A",
        font_color="#E0E0E0",
        directed=True,
        notebook=False,
    )
    net.set_options(physics_opts)

    hidden_ids: set[str] = set()
    rng = random.Random(42)

    l2_nodes = [n for n in sector_data.get("nodes", []) if n["level"] == 2]
    l2_count = max(len(l2_nodes), 1)
    l2_index = 0

    for node in sector_data.get("nodes", []):
        lvl = node["level"]
        if lvl == 3 and not show_level3:
            hidden_ids.add(node["id"])
            continue

        cfg       = LEVEL_CONFIG[lvl]
        grp_color = GROUP_COLORS.get(node.get("group", ""))

        is_center     = lvl == 1
        is_substitute = node.get("group") == "substitute"
        x_hint = y_hint = None

        if lvl == 2:
            angle  = (l2_index / l2_count) * 2 * math.pi
            x_hint = int(math.cos(angle) * 320)
            y_hint = int(math.sin(angle) * 320)
            l2_index += 1
        elif is_substitute:
            angle  = rng.uniform(0, 2 * math.pi)
            x_hint = int(math.cos(angle) * 580)
            y_hint = int(math.sin(angle) * 580)
        elif lvl == 3:
            # upstream/downstream/macro: 중간 반지름 원주
            angle  = rng.uniform(0, 2 * math.pi)
            x_hint = int(math.cos(angle) * 450)
            y_hint = int(math.sin(angle) * 450)

        bg  = grp_color["background"] if grp_color else cfg["color"]
        bdr = grp_color["border"]     if grp_color else cfg["border"]

        net.add_node(
            n_id=node["id"],
            label=node["label"],
            title=_build_tooltip_text(node.get("tooltip", {})),
            color={
                "background": bg,
                "border":     bdr,
                "highlight":  {"background": bg, "border": "#FFFFFF"},
                "hover":      {"background": bg, "border": "#FFFFFFCC"},
            },
            size=cfg["size"],
            shape=cfg["shape"],
            font={"size": cfg["font_size"], "color": "#FFFFFF",
                  "strokeWidth": 4, "strokeColor": "#12122A"},
            x=0       if is_center else x_hint,
            y=0       if is_center else y_hint,
            physics=not is_center,
        )

    for edge in sector_data.get("edges", []):
        if edge["from"] in hidden_ids or edge["to"] in hidden_ids:
            continue
        _add_edge(net, edge)

    raw = net.generate_html()
    raw = _inject_korean_font(raw)
    raw = _inject_click_panel(raw, sector_data)
    return raw
