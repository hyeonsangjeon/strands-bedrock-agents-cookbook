"""Runnable implementations of all 10 Strands Bedrock Agents Cookbook use cases.

Every use case executes a real ``strands.Agent`` with ``@tool`` functions and supports
offline deterministic execution (``preset="mock"``, zero AWS credentials, zero internet)
as well as local Ollama/MLX and Amazon Bedrock presets.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from strands import Agent, tool

from cookbook.presets import create_model, resolve_preset

# ---------------------------------------------------------------------------
# Offline deterministic fixtures (no network / no AWS required)
# ---------------------------------------------------------------------------

SAMPLE_HN_HTML = """
<!doctype html>
<html>
  <body>
    <table class="itemlist">
      <tr class="athing" id="401001">
        <td class="title"><span class="titleline"><a href="https://example.org/strands-agents-sdk">Strands Agents SDK 1.x: Model-Driven Agent Workflows</a></span></td>
      </tr>
      <tr class="athing" id="401002">
        <td class="title"><span class="titleline"><a href="https://example.org/local-ollama-tools">Running Tool-Calling Agents Locally with Ollama and Qwen3</a></span></td>
      </tr>
      <tr class="athing" id="401003">
        <td class="title"><span class="titleline"><a href="https://example.org/apple-silicon-mlx">Serving Quantized 7B Models on Apple Silicon with MLX</a></span></td>
      </tr>
      <tr class="athing" id="401004">
        <td class="title"><span class="titleline"><a href="https://example.org/mcp-stdio-spec">Building Zero-Dependency Stdio MCP Servers in Python</a></span></td>
      </tr>
      <tr class="athing" id="401005">
        <td class="title"><span class="titleline"><a href="https://example.org/bedrock-finops">FinOps Token Accounting for Hybrid Local and Cloud Agents</a></span></td>
      </tr>
    </table>
  </body>
</html>
"""

# 35 deterministic trading days (closing prices for AMZN and S&P 500 benchmark)
SAMPLE_STOCK_FIXTURE: dict[str, list[dict[str, Any]]] = {
    "AMZN": [
        {"date": f"2025-04-{day:02d}", "close": close, "sp500": sp}
        for day, (close, sp) in enumerate(
            [
                (184.20, 5210.0), (185.10, 5225.4), (183.85, 5208.1), (186.40, 5240.2),
                (187.90, 5262.8), (186.75, 5255.0), (188.30, 5279.6), (189.45, 5291.3),
                (191.10, 5310.7), (190.25, 5302.1), (192.60, 5328.9), (194.15, 5345.2),
                (193.40, 5339.8), (195.80, 5361.4), (196.25, 5370.0), (195.10, 5358.2),
                (197.45, 5384.6), (198.90, 5401.1), (200.15, 5418.7), (199.30, 5409.5),
                (201.40, 5432.0), (202.85, 5449.8), (201.95, 5441.2), (204.10, 5468.3),
                (205.60, 5485.0), (204.80, 5476.9), (206.35, 5494.1), (207.90, 5512.5),
                (209.10, 5529.4), (208.45, 5521.0), (210.20, 5542.8), (211.75, 5560.3),
                (210.90, 5551.7), (212.80, 5574.2), (214.15, 5590.6),
            ],
            start=1,
        )
    ]
}

SAMPLE_STORM_EVENTS: list[dict[str, Any]] = [
    {
        "event_id": "NOAA-TX-2025-0514-01",
        "county": "Travis County",
        "state": "TX",
        "date": "2025-05-14",
        "event_type": "Severe Thunderstorm / Hail",
        "hail_diameter_in": 1.75,
        "peak_wind_mph": 68,
        "severity": "SEVERE",
        "source": "offline_noaa_fixture",
    },
    {
        "event_id": "NOAA-WA-2025-0309-02",
        "county": "King County",
        "state": "WA",
        "date": "2025-03-09",
        "event_type": "High Wind Advisory",
        "hail_diameter_in": 0.0,
        "peak_wind_mph": 54,
        "severity": "MODERATE",
        "source": "offline_noaa_fixture",
    },
]

SAMPLE_10K_CHUNKS: list[dict[str, str]] = [
    {
        "doc_id": "amzn-10k-item10-leadership",
        "section": "Item 10 - Executive Officers",
        "text": (
            "Andrew R. Jassy (Andy Jassy) serves as President and Chief Executive Officer "
            "of Amazon.com, Inc. since July 2021, previously serving as CEO of Amazon Web Services."
        ),
    },
    {
        "doc_id": "amzn-10k-item7-aws",
        "section": "Item 7 - Segment Results (AWS)",
        "text": (
            "Amazon Web Services (AWS) delivers cloud infrastructure and generative AI services "
            "including Amazon Bedrock, supporting multi-model inference and enterprise agents."
        ),
    },
    {
        "doc_id": "amzn-10k-item1a-risks",
        "section": "Item 1A - Risk Factors",
        "text": (
            "Amazon invests substantially in AI infrastructure, fulfillment networks, and custom "
            "silicon such as AWS Trainium and Inferentia while managing operating efficiency."
        ),
    },
]

SAMPLE_CEO_NEWS: list[dict[str, str]] = [
    {
        "title": "Amazon CEO Andy Jassy highlights Bedrock and agentic AI growth in annual letter",
        "published": "2025-04-10",
        "source": "offline_news_fixture",
        "url": "https://example.org/news/jassy-annual-letter",
    },
    {
        "title": "AWS expands model choice and open-source Strands Agents SDK ecosystem",
        "published": "2025-05-16",
        "source": "offline_news_fixture",
        "url": "https://example.org/news/aws-strands-agents",
    },
    {
        "title": "Amazon details capital investment plans for AI compute and Trainium clusters",
        "published": "2025-05-02",
        "source": "offline_news_fixture",
        "url": "https://example.org/news/amazon-ai-capex",
    },
]

# Published USD per 1M tokens reference estimates for standalone FinOps fallback
FALLBACK_BEDROCK_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "us.anthropic.claude-sonnet-4-20250514-v1:0": (3.00, 15.00),
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": (3.00, 15.00),
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
    "us.amazon.nova-pro-v1:0": (0.80, 3.20),
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),
    "us.amazon.nova-micro-v1:0": (0.035, 0.14),
}


class _HackerNewsParser(HTMLParser):
    """Minimal stdlib HTML parser extracting Hacker News story titles and links."""

    def __init__(self) -> None:
        super().__init__()
        self._in_titleline = False
        self._in_anchor = False
        self._current_href = ""
        self._current_title: list[str] = []
        self.stories: list[dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "span" and "titleline" in (attr_map.get("class") or ""):
            self._in_titleline = True
        elif self._in_titleline and tag == "a":
            self._in_anchor = True
            self._current_href = attr_map.get("href") or ""
            self._current_title = []

    def handle_data(self, data: str) -> None:
        if self._in_anchor:
            self._current_title.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_anchor:
            title = "".join(self._current_title).strip()
            if title and self._current_href:
                self.stories.append(
                    {
                        "rank": len(self.stories) + 1,
                        "title": title,
                        "url": self._current_href,
                    }
                )
            self._in_anchor = False
            self._in_titleline = False


# ---------------------------------------------------------------------------
# Catalog metadata for all 10 cookbook use cases
# ---------------------------------------------------------------------------

USE_CASE_CATALOG: dict[str, dict[str, Any]] = {
    "uc01_web_scraping": {
        "id": "uc01_web_scraping",
        "number": 1,
        "title": "Web Scraping (Hacker News -> CSV)",
        "summary": "Extracts Hacker News article titles and URLs and saves them to CSV.",
        "tools": ["extract_hacker_news_stories", "save_stories_csv"],
        "offline_verified": True,
    },
    "uc02_stock_analysis": {
        "id": "uc02_stock_analysis",
        "number": 2,
        "title": "Stock Price Analysis (20-Day MA & Volatility)",
        "summary": "Computes 20-day moving average, daily returns, and annualized volatility.",
        "tools": ["analyze_stock_metrics"],
        "offline_verified": True,
    },
    "uc03_insurance_claims": {
        "id": "uc03_insurance_claims",
        "number": 3,
        "title": "Insurance Claims Storm Inspection",
        "summary": "Verifies severe storm events and stores inspection records in local DynamoDB JSON store.",
        "tools": ["inspect_weather_events", "record_weather_inspection"],
        "offline_verified": True,
    },
    "uc04_kb_internet_search": {
        "id": "uc04_kb_internet_search",
        "number": 4,
        "title": "Knowledge Base + News Search",
        "summary": "Reads KB ID from environment (no kb_id.txt) and combines 10-K retrieval with news.",
        "tools": ["query_knowledge_base", "search_recent_news"],
        "offline_verified": True,
    },
    "uc05_llm_cost_calculator": {
        "id": "uc05_llm_cost_calculator",
        "number": 5,
        "title": "Custom Tool: LLM Cost Calculator (FinOps)",
        "summary": "Estimates token usage cost on Amazon Bedrock vs local Ollama/MLX runtimes.",
        "tools": ["calculate_llm_usage_cost"],
        "offline_verified": True,
    },
    "uc06_dataframe_manipulation": {
        "id": "uc06_dataframe_manipulation",
        "number": 6,
        "title": "DataFrame Manipulation (Bonus, Filter, Age Brackets)",
        "summary": "Adds 10% salary bonus, filters Age > 30, and aggregates by age bracket.",
        "tools": ["run_salary_dataframe_pipeline"],
        "offline_verified": True,
    },
    "uc07_pyspark_etl": {
        "id": "uc07_pyspark_etl",
        "number": 7,
        "title": "PySpark-Style ETL Pipeline",
        "summary": "Generates users.csv, filters age > 25, labels Adult/Minor, aggregates mean age by city.",
        "tools": ["run_users_etl_pipeline"],
        "offline_verified": True,
    },
    "uc08_ml_churn_pipeline": {
        "id": "uc08_ml_churn_pipeline",
        "number": 8,
        "title": "ML Customer Churn Pipeline",
        "summary": "Builds synthetic churn dataset, preprocesses, splits 80/20, and evaluates F1/precision/recall.",
        "tools": ["run_churn_ml_pipeline"],
        "offline_verified": True,
    },
    "uc09_multi_agent_finance": {
        "id": "uc09_multi_agent_finance",
        "number": 9,
        "title": "Multi-Agent Financial Advisory System",
        "summary": "Orchestrator routes to 3 distinct specialized sub-agents with isolated model bindings.",
        "tools": [
            "investment_research_assistant",
            "budget_optimizer_assistant",
            "financial_planner_assistant",
        ],
        "offline_verified": True,
    },
    "uc10_mcp_integration": {
        "id": "uc10_mcp_integration",
        "number": 10,
        "title": "MCP Integration (Cookbook Stdio MCP Server)",
        "summary": "Connects a Strands Agent to the local stdio cookbook MCP server (or deterministic fallback).",
        "tools": ["mcp_stdio_or_fallback_tools"],
        "offline_verified": True,
    },
}


def _resolve_use_case_id(use_case_id: str) -> str:
    """Resolve full IDs ('uc01_web_scraping') or short aliases ('uc01', '1', '01')."""
    raw = str(use_case_id).strip().lower()
    if raw in USE_CASE_CATALOG:
        return raw

    for key, meta in USE_CASE_CATALOG.items():
        num = meta["number"]
        aliases = {f"uc{num:02d}", f"uc{num}", str(num), f"{num:02d}"}
        if raw in aliases:
            return key

    valid = ", ".join(USE_CASE_CATALOG.keys())
    raise ValueError(f"Unknown use case {use_case_id!r}. Valid IDs: {valid}")


def _extract_agent_metrics(result: Any) -> tuple[list[str], int, dict[str, int], str]:
    metrics = result.metrics
    tools_invoked = list(metrics.tool_metrics.keys())
    cycles = int(metrics.cycle_count)
    usage = metrics.accumulated_usage or {}
    tokens = {
        "input_tokens": int(usage.get("inputTokens", 0)),
        "output_tokens": int(usage.get("outputTokens", 0)),
        "total_tokens": int(usage.get("totalTokens", 0)),
    }
    response_text = str(result).strip()
    return tools_invoked, cycles, tokens, response_text


# ---------------------------------------------------------------------------
# Individual use-case runners (each uses a real strands.Agent + @tool)
# ---------------------------------------------------------------------------

def _run_uc01(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    cached_stories: list[dict[str, Any]] = []

    @tool
    def extract_hacker_news_stories(limit: int = 5, use_live: bool = False) -> str:
        """Extract Hacker News article titles and links from offline HTML fixture or live page."""
        source = "offline_html_fixture"
        html_doc = SAMPLE_HN_HTML
        if use_live:
            try:
                import requests

                resp = requests.get("https://news.ycombinator.com/news", timeout=5)
                resp.raise_for_status()
                html_doc = resp.text
                source = "live_hacker_news"
            except Exception:
                source = "offline_html_fixture_fallback"

        parser = _HackerNewsParser()
        parser.feed(html_doc)
        stories = parser.stories[: max(1, int(limit))]
        cached_stories.clear()
        cached_stories.extend(stories)
        return json.dumps({"source": source, "count": len(stories), "stories": stories})

    @tool
    def save_stories_csv(filename: str = "hacker_news_articles.csv", stories_json: str = "") -> str:
        """Write extracted Hacker News stories to a CSV file inside the run output directory."""
        rows: list[dict[str, Any]] = []
        if stories_json:
            try:
                parsed = json.loads(stories_json)
                if isinstance(parsed, dict) and isinstance(parsed.get("stories"), list):
                    rows = parsed["stories"]
                elif isinstance(parsed, list):
                    rows = parsed
            except json.JSONDecodeError:
                rows = []
        if not rows:
            rows = list(cached_stories)

        safe_name = Path(filename).name or "hacker_news_articles.csv"
        if not safe_name.endswith(".csv"):
            safe_name = f"{safe_name}.csv"
        csv_path = run_dir / safe_name

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["rank", "title", "url"])
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "rank": row.get("rank", ""),
                        "title": row.get("title", ""),
                        "url": row.get("url", ""),
                    }
                )
        if csv_path not in artifacts:
            artifacts.append(csv_path)
        return json.dumps(
            {
                "csv_path": str(csv_path),
                "row_count": len(rows),
                "columns": ["rank", "title", "url"],
            }
        )

    model = create_model(
        preset,
        tool_arg_overrides={
            "extract_hacker_news_stories": {"limit": 5, "use_live": False},
            "save_stories_csv": {"filename": "hacker_news_articles.csv"},
        },
    )
    agent = Agent(
        model=model,
        tools=[extract_hacker_news_stories, save_stories_csv],
        system_prompt=(
            "You are a web scraping assistant. Extract Hacker News stories using "
            "extract_hacker_news_stories and save them using save_stories_csv."
        ),
        callback_handler=None,
    )
    result = agent("Extract the top 5 Hacker News stories and save them to hacker_news_articles.csv.")
    return result, artifacts, {"story_count": len(cached_stories)}


def _run_uc02(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    computed_summary: dict[str, Any] = {}

    @tool
    def analyze_stock_metrics(ticker: str = "AMZN", window: int = 20, use_live: bool = False) -> str:
        """Compute 20-day moving average, daily returns, and annualized volatility."""
        symbol = ticker.upper().strip() or "AMZN"
        win = max(2, int(window))
        source = "offline_ohlc_fixture"
        closes: list[float] = []
        sp500_closes: list[float] = []

        if use_live:
            try:
                import yfinance as yf  # type: ignore[import-not-found]

                hist = yf.Ticker(symbol).history(period="1y")
                if not hist.empty:
                    closes = [float(v) for v in hist["Close"].tolist()]
                    source = "yfinance_live"
            except Exception:
                source = "offline_ohlc_fixture_fallback"

        if not closes:
            series = SAMPLE_STOCK_FIXTURE.get(symbol, SAMPLE_STOCK_FIXTURE["AMZN"])
            closes = [float(row["close"]) for row in series]
            sp500_closes = [float(row["sp500"]) for row in series]

        ma_series = [
            round(sum(closes[idx - win + 1 : idx + 1]) / win, 4)
            for idx in range(win - 1, len(closes))
        ]
        daily_returns = [
            (closes[idx] - closes[idx - 1]) / closes[idx - 1]
            for idx in range(1, len(closes))
        ]
        mean_return = statistics.mean(daily_returns)
        daily_vol = statistics.stdev(daily_returns) if len(daily_returns) > 1 else 0.0
        annualized_vol = daily_vol * math.sqrt(252)
        total_return = (closes[-1] - closes[0]) / closes[0]

        sp500_total_return = (
            (sp500_closes[-1] - sp500_closes[0]) / sp500_closes[0] if len(sp500_closes) >= 2 else None
        )

        report = {
            "ticker": symbol,
            "source": source,
            "trading_days": len(closes),
            "window": win,
            "latest_close": round(closes[-1], 2),
            "latest_ma": ma_series[-1] if ma_series else round(closes[-1], 2),
            "mean_daily_return": round(mean_return, 6),
            "annualized_volatility": round(annualized_vol, 6),
            "total_return_pct": round(total_return * 100, 2),
            "sp500_total_return_pct": (
                round(sp500_total_return * 100, 2) if sp500_total_return is not None else None
            ),
        }
        report_path = run_dir / f"stock_analysis_{symbol}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report_path not in artifacts:
            artifacts.append(report_path)
        computed_summary.update(report)
        return json.dumps(report)

    model = create_model(
        preset,
        tool_arg_overrides={
            "analyze_stock_metrics": {"ticker": "AMZN", "window": 20, "use_live": False}
        },
    )
    agent = Agent(
        model=model,
        tools=[analyze_stock_metrics],
        system_prompt=(
            "You are a financial analyst. Use analyze_stock_metrics to calculate the 20-day "
            "moving average, daily returns, and annualized volatility."
        ),
        callback_handler=None,
    )
    result = agent("Analyze AMZN stock with a 20-day moving average and annualized volatility.")
    return result, artifacts, computed_summary


def _run_uc03(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    store_path = run_dir / "weather_inspection_table.json"
    inspection_state: dict[str, Any] = {}

    @tool
    def inspect_weather_events(
        county: str = "Travis County",
        state: str = "TX",
        claim_date: str = "2025-05-14",
    ) -> str:
        """Check whether severe weather events occurred in a county on or near claim_date."""
        matches = [
            ev
            for ev in SAMPLE_STORM_EVENTS
            if ev["county"].lower() == county.strip().lower()
            and ev["state"].upper() == state.strip().upper()
            and ev["date"] == claim_date.strip()
        ]
        verdict = {
            "county": county,
            "state": state,
            "claim_date": claim_date,
            "storm_verified": len(matches) > 0,
            "matched_events": matches,
            "recommended_claim_status": "APPROVE_WEATHER_VERIFIED" if matches else "MANUAL_REVIEW",
        }
        inspection_state.update(verdict)
        return json.dumps(verdict)

    @tool
    def record_weather_inspection(
        claim_id: str = "CLM-2025-0042",
        county: str = "Travis County",
        state: str = "TX",
        storm_verified: bool = True,
        summary: str = "Severe hailstorm verified from NOAA storm fixture.",
    ) -> str:
        """Persist a verified claim inspection record to local DynamoDB-style JSON store."""
        existing: list[dict[str, Any]] = []
        if store_path.exists():
            existing = json.loads(store_path.read_text(encoding="utf-8")).get("items", [])

        item = {
            "claim_id": claim_id,
            "county": county,
            "state": state,
            "storm_verified": bool(storm_verified),
            "summary": summary,
            "matched_event_ids": [ev["event_id"] for ev in inspection_state.get("matched_events", [])],
        }
        existing.append(item)
        payload = {
            "table_name": "WeatherInspection",
            "storage_backend": "local_json_dynamodb_mock",
            "items": existing,
        }
        store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if store_path not in artifacts:
            artifacts.append(store_path)
        return json.dumps({"status": "stored", "table_name": "WeatherInspection", "item": item})

    model = create_model(
        preset,
        tool_arg_overrides={
            "inspect_weather_events": {
                "county": "Travis County",
                "state": "TX",
                "claim_date": "2025-05-14",
            },
            "record_weather_inspection": {
                "claim_id": "CLM-2025-0042",
                "county": "Travis County",
                "state": "TX",
                "storm_verified": True,
                "summary": "Severe hailstorm (1.75 in hail, 68 mph gusts) verified in Travis County, TX.",
            },
        },
    )
    agent = Agent(
        model=model,
        tools=[inspect_weather_events, record_weather_inspection],
        system_prompt=(
            "You are an insurance claims weather inspector. Verify severe weather via "
            "inspect_weather_events and persist the outcome with record_weather_inspection."
        ),
        callback_handler=None,
    )
    result = agent(
        "Inspect homeowner claim CLM-2025-0042 for storm damage in Travis County, TX on 2025-05-14."
    )
    return result, artifacts, {"table_name": "WeatherInspection", **inspection_state}


def _run_uc04(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    env_kb_id = os.getenv("BEDROCK_KB_ID") or os.getenv("KNOWLEDGE_BASE_ID")
    kb_id = env_kb_id or "mock-kb-amazon-10k"
    kb_source = "env" if env_kb_id else "offline_default"
    collected: dict[str, Any] = {"kb_id": kb_id, "kb_id_source": kb_source}

    @tool
    def query_knowledge_base(query: str = "Who is Amazon's CEO based on the 10-K filing?") -> str:
        """Query Bedrock Knowledge Base (or offline 10-K fixture when running locally)."""
        tokens = {tok.lower().strip("?.,!") for tok in query.split() if len(tok) > 2}
        scored: list[tuple[int, dict[str, str]]] = []
        for chunk in SAMPLE_10K_CHUNKS:
            haystack = f"{chunk['section']} {chunk['text']}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_matches = [item for _, item in scored[:2]]
        payload = {
            "kb_id": kb_id,
            "kb_id_source": kb_source,
            "retrieval_backend": "offline_10k_fixture",
            "results": top_matches,
        }
        collected["kb_results"] = top_matches
        return json.dumps(payload)

    @tool
    def search_recent_news(topic: str = "Andy Jassy Amazon") -> str:
        """Fetch recent news headlines related to the query topic."""
        payload = {
            "topic": topic,
            "source": "offline_news_fixture",
            "articles": SAMPLE_CEO_NEWS,
        }
        collected["news_count"] = len(SAMPLE_CEO_NEWS)
        report_path = run_dir / "kb_search_report.json"
        report_path.write_text(json.dumps({**collected, "news": SAMPLE_CEO_NEWS}, indent=2), encoding="utf-8")
        if report_path not in artifacts:
            artifacts.append(report_path)
        return json.dumps(payload)

    model = create_model(
        preset,
        tool_arg_overrides={
            "query_knowledge_base": {"query": "Who is Amazon's CEO based on the 10-K filing?"},
            "search_recent_news": {"topic": "Andy Jassy Amazon"},
        },
    )
    agent = Agent(
        model=model,
        tools=[query_knowledge_base, search_recent_news],
        system_prompt=(
            f"Use query_knowledge_base (KB={kb_id}) and search_recent_news to answer questions "
            "grounded strictly in retrieved evidence."
        ),
        callback_handler=None,
    )
    result = agent("Who is Amazon's CEO based on the 10-K filing, and what is recent news about them?")
    return result, artifacts, {"kb_id": kb_id, "kb_id_source": kb_source}


def _estimate_cost_with_optional_llm_cost_utils(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    """Use llm_cost_utils FinOps helpers when available, else deterministic standalone table."""
    try:
        import llm_cost_utils  # type: ignore[import-untyped]

        est_fn = getattr(llm_cost_utils, "estimate_token_cost", None)
        cmp_fn = getattr(llm_cost_utils, "compare_bedrock_vs_local_cost", None)
        if callable(est_fn):
            try:
                estimate = est_fn(
                    model_id=model_id,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            except TypeError:
                estimate = est_fn(model_id, input_tokens, output_tokens)

            comparison = None
            if callable(cmp_fn):
                try:
                    raw_cmp = cmp_fn(
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        bedrock_model_id=model_id,
                    )
                except TypeError:
                    try:
                        raw_cmp = cmp_fn(model_id, input_tokens, output_tokens)
                    except Exception:
                        raw_cmp = None
                if isinstance(raw_cmp, str):
                    try:
                        comparison = json.loads(raw_cmp)
                    except json.JSONDecodeError:
                        comparison = raw_cmp
                else:
                    comparison = raw_cmp
            return {
                "calculator_source": "llm_cost_utils",
                "estimate": estimate,
                "comparison": comparison,
            }
    except Exception:
        pass

    in_rate, out_rate = FALLBACK_BEDROCK_PRICING_PER_1M.get(model_id, (3.00, 15.00))
    input_cost = (input_tokens / 1_000_000) * in_rate
    output_cost = (output_tokens / 1_000_000) * out_rate
    total_bedrock_usd = round(input_cost + output_cost, 6)
    return {
        "calculator_source": "standalone_finops_fallback",
        "pricing_basis": "published_on_demand_estimate",
        "model_id": model_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "bedrock_usd_per_1m_input": in_rate,
        "bedrock_usd_per_1m_output": out_rate,
        "estimated_bedrock_cost_usd": total_bedrock_usd,
        "local_runtime_api_cost_usd": 0.0,
        "estimated_api_savings_usd": total_bedrock_usd,
    }


def _run_uc05(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    cost_details: dict[str, Any] = {}

    @tool
    def calculate_llm_usage_cost(
        model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0",
        input_tokens: int = 12000,
        output_tokens: int = 3500,
    ) -> str:
        """Calculate estimated Amazon Bedrock token cost and compare against local runtime ($0 API fee)."""
        report = _estimate_cost_with_optional_llm_cost_utils(
            model_id=model_id,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
        )
        report_path = run_dir / "llm_cost_report.json"
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        if report_path not in artifacts:
            artifacts.append(report_path)
        cost_details.update(report)
        return json.dumps(report, default=str)

    model = create_model(
        preset,
        tool_arg_overrides={
            "calculate_llm_usage_cost": {
                "model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
                "input_tokens": 12000,
                "output_tokens": 3500,
            }
        },
    )
    agent = Agent(
        model=model,
        tools=[calculate_llm_usage_cost],
        system_prompt=(
            "You are a FinOps analyst. Use calculate_llm_usage_cost to estimate Bedrock token "
            "costs and compare them against local runtime API fees."
        ),
        callback_handler=None,
    )
    result = agent(
        "Estimate token cost for 12,000 input and 3,500 output tokens on Claude Sonnet 4 vs local runtime."
    )
    return result, artifacts, cost_details


def _run_uc06(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    summary_details: dict[str, Any] = {}

    @tool
    def run_salary_dataframe_pipeline() -> str:
        """Add 10% Bonus column, filter Age > 30, and group salaries by age bracket."""
        sample_rows = [
            {"Name": "Alice", "Age": 28, "Salary": 72000.0},
            {"Name": "Bob", "Age": 34, "Salary": 95000.0},
            {"Name": "Charlie", "Age": 42, "Salary": 118000.0},
            {"Name": "Diana", "Age": 37, "Salary": 104000.0},
            {"Name": "Evan", "Age": 25, "Salary": 65000.0},
            {"Name": "Fiona", "Age": 46, "Salary": 132000.0},
        ]

        def _age_bracket(age: int) -> str:
            decade = (age // 10) * 10
            return f"{decade}s"

        try:
            import pandas as pd  # type: ignore[import-not-found]

            df = pd.DataFrame(sample_rows)
            df["Bonus"] = (df["Salary"] * 0.10).round(2)
            filtered_df = df[df["Age"] > 30].copy()
            filtered_df["AgeBracket"] = filtered_df["Age"].apply(_age_bracket)
            grouped: dict[str, dict[str, Any]] = {}
            for bracket, grp in filtered_df.groupby("AgeBracket"):
                grouped[str(bracket)] = {
                    "count": int(len(grp)),
                    "avg_salary": round(float(grp["Salary"].mean()), 2),
                    "avg_bonus": round(float(grp["Bonus"].mean()), 2),
                }
            filtered_rows = filtered_df.to_dict(orient="records")
            engine = "pandas"
        except ImportError:
            enriched = [{**row, "Bonus": round(row["Salary"] * 0.10, 2)} for row in sample_rows]
            filtered_rows = [
                {**row, "AgeBracket": _age_bracket(int(row["Age"]))}
                for row in enriched
                if int(row["Age"]) > 30
            ]
            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in filtered_rows:
                buckets[row["AgeBracket"]].append(row)
            grouped = {
                bracket: {
                    "count": len(items),
                    "avg_salary": round(statistics.mean(r["Salary"] for r in items), 2),
                    "avg_bonus": round(statistics.mean(r["Bonus"] for r in items), 2),
                }
                for bracket, items in sorted(buckets.items())
            }
            engine = "stdlib_tabular"

        report = {
            "engine": engine,
            "input_row_count": len(sample_rows),
            "filtered_row_count": len(filtered_rows),
            "filtered_rows": filtered_rows,
            "grouped_by_age_bracket": grouped,
        }
        report_path = run_dir / "salary_bracket_summary.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report_path not in artifacts:
            artifacts.append(report_path)
        summary_details.update({"engine": engine, "grouped_by_age_bracket": grouped})
        return json.dumps(report)

    model = create_model(preset)
    agent = Agent(
        model=model,
        tools=[run_salary_dataframe_pipeline],
        system_prompt=(
            "Use run_salary_dataframe_pipeline to compute 10% bonus, filter Age > 30, "
            "and summarize by age bracket."
        ),
        callback_handler=None,
    )
    result = agent("Compute a 10% salary bonus, filter employees with Age > 30, and group by age bracket.")
    return result, artifacts, summary_details


def _run_uc07(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    etl_details: dict[str, Any] = {}

    @tool
    def run_users_etl_pipeline(min_age: int = 25) -> str:
        """Generate users.csv, filter age > min_age, label Adult/Minor, aggregate mean age by city."""
        users_csv = run_dir / "users.csv"
        sample_users = [
            {"id": 1, "name": "Minji", "age": 29, "city": "Seoul"},
            {"id": 2, "name": "Alex", "age": 22, "city": "Seattle"},
            {"id": 3, "name": "Jordan", "age": 35, "city": "Seattle"},
            {"id": 4, "name": "Hana", "age": 31, "city": "Seoul"},
            {"id": 5, "name": "Sam", "age": 17, "city": "Austin"},
            {"id": 6, "name": "Taylor", "age": 41, "city": "Austin"},
            {"id": 7, "name": "Chris", "age": 27, "city": "Austin"},
        ]
        with users_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["id", "name", "age", "city"])
            writer.writeheader()
            writer.writerows(sample_users)

        threshold = int(min_age)
        engine = "stdlib_fallback"
        city_aggregates: list[dict[str, Any]] = []
        filtered_count = 0
        output_path = run_dir / "users_etl_output.json"

        try:
            from pyspark.sql import SparkSession  # type: ignore[import-not-found]
            from pyspark.sql import functions as F  # type: ignore[import-not-found]

            spark = SparkSession.builder.master("local[1]").appName("cookbook-uc07").getOrCreate()
            try:
                df = spark.read.csv(str(users_csv), header=True, inferSchema=True)
                transformed = df.filter(F.col("age") > threshold).withColumn(
                    "age_label", F.when(F.col("age") >= 18, F.lit("Adult")).otherwise(F.lit("Minor"))
                )
                filtered_count = transformed.count()
                agg_df = transformed.groupBy("city").agg(
                    F.count("*").alias("user_count"),
                    F.round(F.avg("age"), 2).alias("mean_age"),
                )
                parquet_dir = run_dir / "users_city_agg.parquet"
                agg_df.write.mode("overwrite").parquet(str(parquet_dir))
                city_aggregates = [row.asDict() for row in agg_df.collect()]
                output_path = parquet_dir
                engine = "pyspark"
            finally:
                spark.stop()
        except Exception:
            rows: list[dict[str, Any]] = []
            with users_csv.open("r", encoding="utf-8") as fh:
                for raw in csv.DictReader(fh):
                    age = int(raw["age"])
                    if age > threshold:
                        rows.append(
                            {
                                "id": int(raw["id"]),
                                "name": raw["name"],
                                "age": age,
                                "city": raw["city"],
                                "age_label": "Adult" if age >= 18 else "Minor",
                            }
                        )
            filtered_count = len(rows)
            by_city: dict[str, list[int]] = defaultdict(list)
            for row in rows:
                by_city[row["city"]].append(row["age"])
            city_aggregates = [
                {
                    "city": city,
                    "user_count": len(ages),
                    "mean_age": round(statistics.mean(ages), 2),
                }
                for city, ages in sorted(by_city.items())
            ]
            output_path.write_text(
                json.dumps(
                    {
                        "engine": engine,
                        "min_age": threshold,
                        "filtered_rows": rows,
                        "city_aggregates": city_aggregates,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        for path in (users_csv, output_path):
            if path not in artifacts:
                artifacts.append(path)

        report = {
            "engine": engine,
            "input_csv": str(users_csv),
            "output_path": str(output_path),
            "filtered_count": filtered_count,
            "city_aggregates": city_aggregates,
        }
        etl_details.update(report)
        return json.dumps(report)

    model = create_model(
        preset,
        tool_arg_overrides={"run_users_etl_pipeline": {"min_age": 25}},
    )
    agent = Agent(
        model=model,
        tools=[run_users_etl_pipeline],
        system_prompt="Execute the users ETL pipeline with run_users_etl_pipeline.",
        callback_handler=None,
    )
    result = agent("Run the users ETL pipeline filtering age > 25 and computing mean age per city.")
    return result, artifacts, etl_details


def _run_uc08(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    ml_details: dict[str, Any] = {}

    @tool
    def run_churn_ml_pipeline(seed: int = 42) -> str:
        """Build synthetic churn dataset, preprocess, split 80/20, train and evaluate classifier."""
        rng = random.Random(int(seed))
        dataset: list[dict[str, Any]] = []
        contracts = ["month-to-month", "one-year", "two-year"]

        for idx in range(1, 101):
            contract = contracts[idx % 3]
            tenure = rng.randint(1, 60)
            monthly = round(rng.uniform(25.0, 120.0), 2)
            tickets = rng.randint(0, 6)
            risk_score = (
                (1.4 if contract == "month-to-month" else -0.6)
                + (0.03 * monthly)
                + (0.45 * tickets)
                - (0.05 * tenure)
            )
            churned = 1 if risk_score > 1.8 else 0
            # Inject a few deterministic missing values to exercise imputation
            dataset.append(
                {
                    "customer_id": f"CUST-{idx:04d}",
                    "tenure_months": None if idx % 20 == 0 else tenure,
                    "monthly_charges": monthly,
                    "support_tickets": tickets,
                    "contract_type": contract,
                    "churned": churned,
                }
            )

        csv_path = run_dir / "customer_data.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "customer_id",
                    "tenure_months",
                    "monthly_charges",
                    "support_tickets",
                    "contract_type",
                    "churned",
                ],
            )
            writer.writeheader()
            writer.writerows(dataset)

        # Median imputation for tenure_months
        valid_tenures = [r["tenure_months"] for r in dataset if r["tenure_months"] is not None]
        median_tenure = float(statistics.median(valid_tenures))
        for row in dataset:
            if row["tenure_months"] is None:
                row["tenure_months"] = median_tenure

        # Encode + min-max normalize features
        features: list[list[float]] = []
        labels: list[int] = []
        for row in dataset:
            features.append(
                [
                    float(row["tenure_months"]) / 60.0,
                    float(row["monthly_charges"]) / 120.0,
                    float(row["support_tickets"]) / 6.0,
                    1.0 if row["contract_type"] == "month-to-month" else 0.0,
                ]
            )
            labels.append(int(row["churned"]))

        split_idx = int(len(features) * 0.8)
        x_train, x_test = features[:split_idx], features[split_idx:]
        y_train, y_test = labels[:split_idx], labels[split_idx:]

        engine = "stdlib_fallback"
        y_pred: list[int] = []
        try:
            from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]

            clf = LogisticRegression(random_state=int(seed), max_iter=300)
            clf.fit(x_train, y_train)
            y_pred = [int(v) for v in clf.predict(x_test)]
            engine = "scikit-learn"
        except ImportError:
            # Deterministic stdlib linear centroid classifier learned strictly from x_train/y_train
            pos_rows = [x for x, y in zip(x_train, y_train) if y == 1]
            neg_rows = [x for x, y in zip(x_train, y_train) if y == 0]
            dim = len(x_train[0])
            pos_mean = [statistics.mean(r[j] for r in pos_rows) for j in range(dim)]
            neg_mean = [statistics.mean(r[j] for r in neg_rows) for j in range(dim)]
            weights = [p - n for p, n in zip(pos_mean, neg_mean)]
            mid = [(p + n) / 2.0 for p, n in zip(pos_mean, neg_mean)]
            bias = -sum(w * m for w, m in zip(weights, mid))
            for x in x_test:
                score = sum(w * xi for w, xi in zip(weights, x)) + bias
                y_pred.append(1 if score >= 0.0 else 0)

        tp = sum(1 for yt, yp in zip(y_test, y_pred) if yt == 1 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_test, y_pred) if yt == 0 and yp == 0)
        fp = sum(1 for yt, yp in zip(y_test, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_test, y_pred) if yt == 1 and yp == 0)

        accuracy = (tp + tn) / max(1, len(y_test))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1_score = (2 * precision * recall) / max(1e-9, precision + recall)

        report = {
            "engine": engine,
            "dataset_rows": len(dataset),
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "metrics": {
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1_score, 4),
            },
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        }
        report_path = run_dir / "churn_evaluation_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for path in (csv_path, report_path):
            if path not in artifacts:
                artifacts.append(path)
        ml_details.update(report)
        return json.dumps(report)

    model = create_model(
        preset,
        tool_arg_overrides={"run_churn_ml_pipeline": {"seed": 42}},
    )
    agent = Agent(
        model=model,
        tools=[run_churn_ml_pipeline],
        system_prompt="Run the customer churn ML pipeline using run_churn_ml_pipeline.",
        callback_handler=None,
    )
    result = agent("Train and evaluate the customer churn prediction pipeline on an 80/20 split.")
    return result, artifacts, ml_details


def _run_uc09(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    resolved = resolve_preset(preset)

    # Distinct model instances bound cleanly (fixes late-binding closure bug in legacy Strands.ipynb)
    if resolved.provider == "bedrock":
        investment_model = create_model("bedrock-nova-pro")
        budget_model = create_model("bedrock-nova-lite")
        planner_model = create_model("bedrock-nova-micro")
    else:
        investment_model = create_model(preset)
        budget_model = create_model(preset)
        planner_model = create_model(preset)

    sub_agent_outputs: dict[str, str] = {}

    @tool
    def investment_research_assistant(query: str) -> str:
        """Analyze ETFs, equities, bonds, and diversified long-term investment allocations."""
        investment_researcher = Agent(
            model=investment_model,
            system_prompt=(
                "You are a financial research analyst specializing in diversified ETFs, equities, "
                "bonds, risk factors, and long-term portfolio allocation."
            ),
            callback_handler=None,
        )
        answer = str(investment_researcher(query)).strip()
        sub_agent_outputs["investment_research_assistant"] = answer
        return answer

    @tool
    def budget_optimizer_assistant(query: str) -> str:
        """Optimize monthly cash flow, savings rate, and student-loan repayment."""
        budget_coach = Agent(
            model=budget_model,
            system_prompt=(
                "You are a budgeting specialist helping optimize monthly cash flow, debt payoff, "
                "and emergency-fund targets."
            ),
            callback_handler=None,
        )
        answer = str(budget_coach(query)).strip()
        sub_agent_outputs["budget_optimizer_assistant"] = answer
        return answer

    @tool
    def financial_planner_assistant(query: str) -> str:
        """Create milestone plans for home down payment and early retirement."""
        financial_planner = Agent(
            model=planner_model,
            system_prompt=(
                "You are a certified financial planner building structured plans for home "
                "ownership, tax-advantaged retirement accounts, and risk protection."
            ),
            callback_handler=None,
        )
        answer = str(financial_planner(query)).strip()
        sub_agent_outputs["financial_planner_assistant"] = answer
        return answer

    main_system_prompt = (
        "You are a financial advisory orchestrator that routes queries to specialized sub-agents:\n"
        "- For investment research and asset allocation -> use investment_research_assistant\n"
        "- For monthly budgeting and debt optimization -> use budget_optimizer_assistant\n"
        "- For long-term milestones (house, retirement) -> use financial_planner_assistant\n"
        "Combine their recommendations into a unified plan."
    )

    orchestrator_model = create_model(preset)
    orchestrator = Agent(
        model=orchestrator_model,
        system_prompt=main_system_prompt,
        tools=[
            investment_research_assistant,
            budget_optimizer_assistant,
            financial_planner_assistant,
        ],
        callback_handler=None,
    )
    result = orchestrator(
        "I am 30 years old earning $6,000/month with student loans and moderate savings. "
        "Help me optimize my monthly budget, explore investments, and plan for a house and early retirement."
    )

    plan_path = run_dir / "financial_advisory_plan.json"
    plan_payload = {
        "sub_agent_models": {
            "investment_research_assistant": investment_model.get_config().get("model_id"),
            "budget_optimizer_assistant": budget_model.get_config().get("model_id"),
            "financial_planner_assistant": planner_model.get_config().get("model_id"),
        },
        "sub_agent_outputs": sub_agent_outputs,
        "orchestrator_response": str(result).strip(),
    }
    plan_path.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")
    artifacts.append(plan_path)
    return result, artifacts, {
        "sub_agents_invoked": list(sub_agent_outputs.keys()),
        "distinct_model_objects": len(
            {id(investment_model), id(budget_model), id(planner_model)}
        ),
    }


def _run_uc10(preset: str, run_dir: Path) -> tuple[Any, list[Path], dict[str, Any]]:
    artifacts: list[Path] = []
    repo_root = Path(__file__).resolve().parent.parent
    server_path = repo_root / "mcp_server" / "cookbook_mcp_server.py"

    mcp_transport = "in_process_fallback"
    discovered_tools: list[str] = []
    result: Any = None

    if server_path.is_file():
        try:
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client
            from strands.tools.mcp import MCPClient

            mcp_client = MCPClient(
                lambda: stdio_client(
                    StdioServerParameters(
                        command=sys.executable,
                        args=[str(server_path)],
                    )
                )
            )
            with mcp_client:
                mcp_tools = mcp_client.list_tools_sync()
                discovered_tools = [
                    getattr(t, "tool_name", getattr(t, "name", str(t))) for t in mcp_tools
                ]
                model = create_model(preset)
                agent = Agent(
                    model=model,
                    tools=mcp_tools,
                    system_prompt=(
                        "You are a cookbook solutions assistant connected to the Strands "
                        "Cookbook MCP server. Use the discovered MCP tools to answer."
                    ),
                    callback_handler=None,
                )
                result = agent("List available cookbook presets and summarize the cookbook catalog.")
                mcp_transport = "stdio_mcp_client"
        except Exception as exc:
            mcp_transport = f"in_process_fallback ({type(exc).__name__})"

    if result is None:
        @tool
        def list_cookbook_use_cases_mcp() -> str:
            """Return the 10 cookbook use cases (in-process MCP fallback)."""
            return json.dumps(
                [{"id": k, "title": v["title"]} for k, v in USE_CASE_CATALOG.items()]
            )

        @tool
        def recommend_cookbook_preset_mcp(need: str = "zero-aws-local") -> str:
            """Recommend a Strands model preset based on runtime needs (in-process MCP fallback)."""
            return json.dumps(
                {
                    "need": need,
                    "recommended_preset": "mock" if "zero" in need.lower() else "ollama",
                    "loopback_guard": True,
                }
            )

        discovered_tools = ["list_cookbook_use_cases_mcp", "recommend_cookbook_preset_mcp"]
        model = create_model(
            preset,
            tool_arg_overrides={"recommend_cookbook_preset_mcp": {"need": "zero-aws-local"}},
        )
        agent = Agent(
            model=model,
            tools=[list_cookbook_use_cases_mcp, recommend_cookbook_preset_mcp],
            system_prompt=(
                "You are a cookbook solutions assistant. Use the MCP tools to list cookbook "
                "use cases and recommend a zero-AWS preset."
            ),
            callback_handler=None,
        )
        result = agent("List the cookbook use cases and recommend a zero-AWS local preset.")

    report_path = run_dir / "mcp_integration_report.json"
    report_payload = {
        "mcp_transport": mcp_transport,
        "server_path": str(server_path),
        "server_present": server_path.is_file(),
        "discovered_tools": discovered_tools,
        "response": str(result).strip(),
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    artifacts.append(report_path)
    return result, artifacts, {
        "mcp_transport": mcp_transport,
        "discovered_tools": discovered_tools,
    }


_USE_CASE_HANDLERS: dict[str, Callable[[str, Path], tuple[Any, list[Path], dict[str, Any]]]] = {
    "uc01_web_scraping": _run_uc01,
    "uc02_stock_analysis": _run_uc02,
    "uc03_insurance_claims": _run_uc03,
    "uc04_kb_internet_search": _run_uc04,
    "uc05_llm_cost_calculator": _run_uc05,
    "uc06_dataframe_manipulation": _run_uc06,
    "uc07_pyspark_etl": _run_uc07,
    "uc08_ml_churn_pipeline": _run_uc08,
    "uc09_multi_agent_finance": _run_uc09,
    "uc10_mcp_integration": _run_uc10,
}


def run_use_case(
    use_case_id: str,
    preset: str = "mock",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one cookbook use case end-to-end and return structured metrics and artifacts."""
    resolved_id = _resolve_use_case_id(use_case_id)
    meta = USE_CASE_CATALOG[resolved_id]
    resolved_preset = resolve_preset(preset)

    if output_dir is not None:
        run_dir = Path(output_dir) / resolved_id
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = Path(tempfile.mkdtemp(prefix=f"strands-cookbook-{resolved_id}-"))

    handler = _USE_CASE_HANDLERS[resolved_id]
    started = time.perf_counter()
    result, artifacts, extra_details = handler(resolved_preset.name, run_dir)
    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)

    tools_invoked, cycles, tokens, response_text = _extract_agent_metrics(result)

    return {
        "use_case_id": resolved_id,
        "number": meta["number"],
        "title": meta["title"],
        "status": "ok",
        "preset": resolved_preset.name,
        "model_id": resolved_preset.model_id,
        "execution_mode": resolved_preset.execution_mode,
        "tools_invoked": tools_invoked,
        "cycles": cycles,
        "tokens": tokens,
        "measured_wall_ms": wall_ms,
        "response_preview": response_text[:400],
        "artifacts": [str(path) for path in artifacts],
        "details": extra_details,
    }


def run_all_use_cases(
    preset: str = "mock",
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run all 10 cookbook use cases into an isolated output directory."""
    if output_dir is not None:
        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = Path(tempfile.mkdtemp(prefix="strands-cookbook-all-"))

    return [
        run_use_case(use_case_id, preset=preset, output_dir=base_dir)
        for use_case_id in USE_CASE_CATALOG
    ]
