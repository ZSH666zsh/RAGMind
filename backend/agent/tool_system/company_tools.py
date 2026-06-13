import json
import urllib.request

from config import Config


"""
联网搜索公司与岗位信息。

默认使用 Tavily。
你也可以之后替换成 SerpAPI、Bing Search、自己的搜索服务。
工具层只返回结构化搜索结果，不负责生成最终回答。
"""

import json
import urllib.request

from config import Config


LOW_QUALITY_KEYWORDS = [
    "牛客", "脉脉", "知乎", "论坛", "面经",
    "一面", "二面", "三面", "笔试", "八股",
]


def search_company_info(company_name: str, position_name: str = "") -> dict:
    if Config.SEARCH_API != "tavily":
        return {
            "ok": False,
            "source": Config.SEARCH_API,
            "error": "Only tavily is currently supported",
            "results": [],
        }

    if not Config.TAVILY_API_KEY:
        return {
            "ok": False,
            "source": "tavily",
            "error": "TAVILY_API_KEY is not configured",
            "results": [],
        }

    query = f"{company_name} {position_name} 官方 招聘 技术栈 业务 AI Agent 实习"

    payload = json.dumps({
        "api_key": Config.TAVILY_API_KEY,
        "query": query,
        "search_depth": "basic",
        "max_results": 8,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        raw_results = data.get("results", [])
        filtered = []

        for item in raw_results:
            title = item.get("title", "")
            content = item.get("content", "")
            merged = title + " " + content

            if any(k in merged for k in LOW_QUALITY_KEYWORDS):
                continue

            filtered.append({
                "title": title[:120],
                "content": content[:300],
                "url": item.get("url", ""),
                "score": item.get("score", 0),
            })

        return {
            "ok": True,
            "source": "tavily",
            "query": query,
            "results": filtered[:3],
            "raw_count": len(raw_results),
            "filtered_count": len(filtered),
        }

    except Exception as e:
        return {
            "ok": False,
            "source": "tavily",
            "error": str(e),
            "results": [],
        }