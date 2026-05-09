"""
크롤링 레이어 — Naver Finance 리서치 + 금융 뉴스 RSS 수집.
네트워크 오류 시 빈 리스트를 반환하여 앱을 중단시키지 않는다.
"""

import re
import time
from datetime import datetime

import feedparser
import requests
from bs4 import BeautifulSoup

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
    "Referer": "https://finance.naver.com/",
}

# 수집할 RSS 피드 목록 (한국 금융 뉴스)
_RSS_FEEDS = [
    {
        "name": "한국경제 증권",
        "url": "https://www.hankyung.com/feed/securities",
    },
    {
        "name": "연합뉴스 경제",
        "url": "https://www.yonhapnewstv.co.kr/feed/",
    },
    {
        "name": "매일경제 증권",
        "url": "https://www.mk.co.kr/rss/40300001/",
    },
]


# ── Naver Finance 리서치 ────────────────────────────────────────────

def fetch_naver_research(max_items: int = 20) -> list[dict]:
    """
    Naver Finance 산업 분석 리서치 목록을 스크래핑하여 반환.

    반환 형식: [{"title": str, "firm": str, "date": str, "summary": str}]
    """
    results = []
    try:
        url = "https://finance.naver.com/research/industry_list.naver"
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        resp.raise_for_status()
        resp.encoding = "euc-kr"

        soup = BeautifulSoup(resp.text, "html.parser")
        rows = soup.select("table.type_1 tr")

        for row in rows:
            cols = row.find_all("td")
            if len(cols) < 4:
                continue
            title_tag = cols[0].find("a")
            if not title_tag:
                continue

            title = title_tag.get_text(strip=True)
            firm  = cols[1].get_text(strip=True)
            date  = cols[3].get_text(strip=True)

            if not title:
                continue

            results.append({
                "title":   title,
                "firm":    firm,
                "date":    date,
                "summary": title,  # 목록 페이지에는 본문 없음
                "source":  "naver_research",
            })

            if len(results) >= max_items:
                break

    except Exception as e:
        results.append({
            "title":   f"[Naver 수집 오류] {e}",
            "firm":    "",
            "date":    "",
            "summary": "",
            "source":  "error",
        })

    return results


def fetch_naver_stock_reports(max_items: int = 15) -> list[dict]:
    """
    Naver Finance 종목 분석 리포트 목록 스크래핑.
    """
    results = []
    try:
        url = "https://finance.naver.com/research/company_list.naver"
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        resp.raise_for_status()
        resp.encoding = "euc-kr"

        soup = BeautifulSoup(resp.text, "html.parser")
        rows = soup.select("table.type_1 tr")

        for row in rows:
            cols = row.find_all("td")
            if len(cols) < 5:
                continue
            title_tag = cols[1].find("a")
            stock_tag = cols[0].find("a")
            if not title_tag:
                continue

            results.append({
                "title":   title_tag.get_text(strip=True),
                "stock":   stock_tag.get_text(strip=True) if stock_tag else "",
                "firm":    cols[2].get_text(strip=True),
                "date":    cols[4].get_text(strip=True),
                "summary": title_tag.get_text(strip=True),
                "source":  "naver_stock_report",
            })

            if len(results) >= max_items:
                break

    except Exception as e:
        pass  # 종목 리포트 실패는 무시

    return results


# ── RSS 뉴스 피드 ───────────────────────────────────────────────────

def fetch_rss_news(max_items_per_feed: int = 10) -> list[dict]:
    """
    RSS 피드에서 최신 금융 뉴스 헤드라인·요약을 수집.
    """
    results = []
    for feed_info in _RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_info["url"])
            for entry in feed.entries[:max_items_per_feed]:
                summary = entry.get("summary", "") or entry.get("description", "")
                # HTML 태그 제거
                summary = re.sub(r"<[^>]+>", "", summary).strip()
                summary = summary[:200]  # 길이 제한

                results.append({
                    "title":   entry.get("title", ""),
                    "summary": summary,
                    "date":    entry.get("published", ""),
                    "source":  feed_info["name"],
                })
        except Exception:
            continue  # 개별 피드 실패는 건너뜀

    return results


# ── 통합 수집 ───────────────────────────────────────────────────────

def collect_market_text(
    include_research: bool = True,
    include_rss: bool = True,
) -> str:
    """
    Naver 리서치 + RSS 뉴스를 수집하여 Gemini에 전달할 단일 텍스트로 합친다.

    반환값: 개행으로 구분된 제목·요약 텍스트 (최대 ~4000자)
    """
    lines = []
    collected_count = 0

    if include_research:
        industry_items = fetch_naver_research(max_items=20)
        stock_items    = fetch_naver_stock_reports(max_items=10)
        all_reports    = industry_items + stock_items

        if all_reports:
            lines.append("=== Naver Finance 리서치 보고서 ===")
        for item in all_reports:
            if item.get("source") == "error":
                continue
            line = f"[{item.get('firm','')}] {item['title']}"
            if item.get("stock"):
                line = f"[{item['stock']}·{item.get('firm','')}] {item['title']}"
            lines.append(line)
            collected_count += 1

    if include_rss:
        news_items = fetch_rss_news(max_items_per_feed=10)
        if news_items:
            lines.append("\n=== 금융 뉴스 헤드라인 ===")
        for item in news_items:
            if not item.get("title"):
                continue
            line = f"[{item['source']}] {item['title']}"
            if item.get("summary"):
                line += f" — {item['summary'][:80]}"
            lines.append(line)
            collected_count += 1

    # 총 길이를 4000자 이내로 제한 (Gemini 프롬프트 효율화)
    full_text = "\n".join(lines)
    if len(full_text) > 4000:
        full_text = full_text[:4000] + "\n...(이하 생략)"

    return full_text, collected_count
