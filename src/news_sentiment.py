"""Live Federal Reserve & US Treasury News Sentiment Scanner + Macro Event Calendar.

Sources (verified reachable without paid API keys):
1. Federal Reserve Official Press & Speeches RSS: https://www.federalreserve.gov/feeds/press_all.xml
2. Google News US Treasury / FOMC / Inflation RSS

Scores headlines with a fixed-income hawkish/dovish lexicon (from a US Treasury bond-price perspective):
- Positive score (+) = Dovish / Disinflation / Growth Cooling / Flight-to-Quality -> Bullish Treasuries (Long ZN/ZF)
- Negative score (-) = Hawkish / Hot Inflation / Strong Labor / Heavy Supply -> Bearish Treasuries (Short ZN/ZF)
"""

from __future__ import annotations

import json
import math
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import requests

BJT = ZoneInfo("Asia/Shanghai")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

FED_RSS_URL = "https://www.federalreserve.gov/feeds/press_all.xml"
CNBC_FED_RSS_URL = "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"
YAHOO_NEWS_URLS = [
    "https://query2.finance.yahoo.com/v1/finance/search?q=Treasury&quotesCount=0&newsCount=12",
    "https://query2.finance.yahoo.com/v1/finance/search?q=TLT&quotesCount=0&newsCount=10",
]
GOOGLE_NEWS_UST_RSS_URL = (
    "https://news.google.com/rss/search?"
    "q=US+Treasury+yields+OR+Federal+Reserve+OR+FOMC+OR+CPI+OR+payrolls&hl=en-US&gl=US&ceid=US:en"
)

# Lexicon weights from BOND PRICE perspective (+ = Bullish Treasuries / Lower Yields, - = Bearish / Higher Yields)
BOND_LEXICON: Dict[str, float] = {
    # Bullish bonds / Dovish / Risk-off
    "rate cut": 1.4,
    "rate cuts": 1.4,
    "cut rates": 1.4,
    "dovish": 1.5,
    "easing": 1.0,
    "slowdown": 1.1,
    "recession": 1.4,
    "cooling": 1.1,
    "disinflation": 1.4,
    "unemployment rises": 1.3,
    "jobless claims rise": 1.1,
    "weak payrolls": 1.3,
    "miss expectations": 0.9,
    "safe haven": 1.2,
    "flight to quality": 1.3,
    "yields fall": 0.9,
    "yields drop": 0.9,
    "yields slide": 0.9,
    "yields decline": 0.9,
    "treasury rally": 1.0,
    "bond rally": 1.0,
    "strong auction": 1.0,
    "solid demand": 0.8,
    "pause": 0.7,
    "soft landing": 0.4,
    # Bearish bonds / Hawkish / Hot inflation / Supply
    "rate hike": -1.5,
    "hike rates": -1.5,
    "hawkish": -1.5,
    "higher for longer": -1.4,
    "sticky inflation": -1.3,
    "hot inflation": -1.4,
    "inflation accelerates": -1.4,
    "inflation rises": -1.2,
    "hot cpi": -1.4,
    "strong payrolls": -1.2,
    "tight labor": -1.0,
    "tariff": -0.7,
    "tariffs": -0.7,
    "fiscal deficit": -0.9,
    "debt supply": -0.9,
    "weak auction": -1.1,
    "tail": -0.6,
    "yields surge": -1.0,
    "yields jump": -1.0,
    "yields climb": -0.9,
    "yields rise": -0.9,
    "yields hit": -0.6,
    "sell-off": -0.9,
    "selloff": -0.9,
    "resilient economy": -0.8,
    "rebound": -0.5,
}

NEGATIONS = ("not", "no", "unlikely", "less", "never", "without", "fails to", "fades")

# Key recurring & Dec 2026 - Jan 2027 US Macro Event Risk Windows (100% Beijing Time BJT = UTC+8)
MACRO_EVENT_CALENDAR: List[Dict[str, str]] = [
    {"date": "2026-12-09", "time_bjt": "02:00 BJT", "event": "美国 3年期国债拍卖结果 (美东12-08 13:00)", "impact": "HIGH"},
    {"date": "2026-12-10", "time_bjt": "02:00 BJT", "event": "美国 10年期国债拍卖结果 (美东12-09 13:00)", "impact": "HIGH"},
    {"date": "2026-12-10", "time_bjt": "21:30 BJT", "event": "美国初请失业金人数 (美东12-10 08:30)", "impact": "HIGH"},
    {"date": "2026-12-11", "time_bjt": "02:00 BJT", "event": "美国 30年期国债拍卖结果 (美东12-10 13:00)", "impact": "HIGH"},
    {"date": "2026-12-11", "time_bjt": "21:30 BJT", "event": "美国 CPI / PPI 通胀数据发布窗口 (美东12-11 08:30)", "impact": "CRITICAL"},
    {"date": "2026-12-17", "time_bjt": "03:00 BJT", "event": "美联储 FOMC 利率决议 & 鲍威尔发布会 (美东12-16 14:00)", "impact": "CRITICAL"},
    {"date": "2026-12-17", "time_bjt": "21:30 BJT", "event": "美国初请失业金 & 费城联储制造业指数 (美东12-17 08:30)", "impact": "MEDIUM"},
    {"date": "2026-12-23", "time_bjt": "21:30 BJT", "event": "美国核心 PCE 物价 / GDP 终值 (圣诞前薄流动性窗口)", "impact": "HIGH"},
    {"date": "2026-12-25", "time_bjt": "全天休市 BJT", "event": "圣诞节假期 - CME 美债期货休市", "impact": "HOLIDAY"},
    {"date": "2027-01-01", "time_bjt": "全天休市 BJT", "event": "元旦假期 - CME 美债期货休市", "impact": "HOLIDAY"},
    {"date": "2027-01-08", "time_bjt": "21:30 BJT", "event": "美国 12月非农就业报告 NFP (美东01-08 08:30)", "impact": "CRITICAL"},
]


def _score_headline(text: str) -> Tuple[float, List[str]]:
    low = text.lower()
    total = 0.0
    hits: List[str] = []
    for phrase, weight in BOND_LEXICON.items():
        idx = low.find(phrase)
        if idx != -1:
            # Check 25 chars before match for negation
            prefix = low[max(0, idx - 25) : idx]
            neg = any(re.search(rf"\b{n}\b", prefix) for n in NEGATIONS)
            adj_w = -0.6 * weight if neg else weight
            total += adj_w
            tag = f"{'NOT ' if neg else ''}{phrase}({adj_w:+.1f})"
            hits.append(tag)
    # Squash into [-1, 1]
    score = math.tanh(total / 2.0)
    return score, hits


def _parse_pub_dt(pub_str: str) -> datetime:
    if not pub_str:
        return datetime.now(timezone.utc)
    try:
        dt = parsedate_to_datetime(pub_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def _build_news_item(
    source_name: str,
    title: str,
    link: str,
    pub_dt: datetime,
    now_utc: datetime,
) -> Dict[str, object] | None:
    age_hours = max(0.0, (now_utc - pub_dt).total_seconds() / 3600.0)
    if age_hours > 168:
        return None
    score, hits = _score_headline(title)
    recency_w = math.exp(-math.log(2) * age_hours / 24.0)
    if source_name == "Fed Official":
        recency_w *= 1.25
    if score > 0.15:
        label_cn = "偏多美债/鸽派"
    elif score < -0.15:
        label_cn = "偏空美债/鹰派"
    else:
        label_cn = "中性/观望"
    return {
        "source": source_name,
        "title": title,
        "link": link,
        "pub_bjt": pub_dt.astimezone(BJT).strftime("%m-%d %H:%M BJT"),
        "age_hours": round(age_hours, 1),
        "score": round(score, 3),
        "weight": round(recency_w, 3),
        "label_cn": label_cn,
        "matched_terms": hits,
    }


def _fetch_rss_source(source_name: str, url: str, timeout_sec: float, now_utc: datetime) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout_sec)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:15]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if not title:
                continue
            built = _build_news_item(source_name, title, link, _parse_pub_dt(pub), now_utc)
            if built is not None:
                out.append(built)
    except Exception:
        pass
    return out


def _fetch_yahoo_news_source(url: str, now_utc: datetime) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=7.5)
        resp.raise_for_status()
        news_list = resp.json().get("news", []) or []
        for art in news_list:
            title = str(art.get("title") or "").strip()
            link = str(art.get("link") or "").strip()
            pub_ts = art.get("providerPublishTime")
            if not title or not pub_ts:
                continue
            pub_dt = datetime.fromtimestamp(float(pub_ts), tz=timezone.utc)
            publisher = str(art.get("publisher") or "Yahoo Finance")
            built = _build_news_item(publisher, title, link, pub_dt, now_utc)
            if built is not None:
                out.append(built)
    except Exception:
        pass
    return out


def fetch_live_macro_news(max_items: int = 20) -> Dict[str, object]:
    """Fetch and score live Fed, CNBC & Yahoo Finance US Treasury headlines concurrently."""
    items: List[Dict[str, object]] = []
    now_utc = datetime.now(timezone.utc)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futures = [
            ex.submit(_fetch_rss_source, "Fed Official", FED_RSS_URL, 7.5, now_utc),
            ex.submit(_fetch_rss_source, "CNBC Economy", CNBC_FED_RSS_URL, 7.5, now_utc),
            ex.submit(_fetch_rss_source, "Google News", GOOGLE_NEWS_UST_RSS_URL, 5.0, now_utc),
        ]
        for y_url in YAHOO_NEWS_URLS:
            futures.append(ex.submit(_fetch_yahoo_news_source, y_url, now_utc))
        for fut in as_completed(futures):
            items.extend(fut.result())

    # Deduplicate similar titles and sort by recency
    seen = set()
    unique_items: List[Dict[str, object]] = []
    for it in sorted(items, key=lambda x: x["age_hours"]):
        key = it["title"][:45].lower()
        if key not in seen:
            seen.add(key)
            unique_items.append(it)

    scored_items = [it for it in unique_items if abs(it["score"]) > 0.05]
    if scored_items:
        w_sum = sum(it["weight"] for it in scored_items)
        agg_score = sum(it["score"] * it["weight"] for it in scored_items) / max(w_sum, 1e-6)
    else:
        agg_score = 0.0

    agg_score = max(-1.0, min(1.0, agg_score))
    if agg_score >= 0.18:
        regime_cn = "偏鸽派 / 利多美债价格"
    elif agg_score <= -0.18:
        regime_cn = "偏鹰派 / 利空美债价格"
    else:
        regime_cn = "消息面中性"

    # Upcoming macro event risk warning strictly in Beijing Time (BJT)
    now_bjt_hm = datetime.now(BJT).strftime("%Y-%m-%d %H:%M")
    today_str = now_bjt_hm[:10]
    upcoming: List[Dict[str, str]] = []
    for ev in MACRO_EVENT_CALENDAR:
        if re.match(r"^\d{2}:\d{2}", ev["time_bjt"]):
            if f"{ev['date']} {ev['time_bjt'][:5]}" >= now_bjt_hm:
                upcoming.append(ev)
        elif ev["date"] >= today_str:
            upcoming.append(ev)
    upcoming = upcoming[:5]

    news_cache = Path(__file__).resolve().parent.parent / "data" / "cache" / "last_news.json"
    news_cache.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "fetched_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "aggregate_score": round(agg_score, 3),
        "regime_cn": regime_cn,
        "total_headlines": len(unique_items),
        "scored_headlines": len(scored_items),
        "top_headlines": unique_items[:max_items],
        "upcoming_events": upcoming,
    }
    if unique_items:
        try:
            news_cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    elif news_cache.exists():
        try:
            cached = json.loads(news_cache.read_text(encoding="utf-8"))
            cached["upcoming_events"] = upcoming
            for it in cached.get("top_headlines", []) or []:
                pub_s = str(it.get("pub_bjt", ""))
                if pub_s and not pub_s.endswith("BJT"):
                    it["pub_bjt"] = f"{pub_s} BJT"
            return cached
        except Exception:
            pass
    return result
