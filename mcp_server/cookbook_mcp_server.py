#!/usr/bin/env python3
"""Zero-dependency Python stdlib MCP (Model Context Protocol) stdio server.

Exposes 5 cookbook tools and 2 read-only resources for the Strands Bedrock
Agents Cookbook over newline-delimited JSON-RPC 2.0 on stdin/stdout.

Runs on stock Python 3.10-3.15 with ZERO third-party dependencies.
All diagnostic output (if any) is strictly restricted to stderr so stdout
remains 100% pure JSON-RPC frames.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SERVER_NAME = "strands-bedrock-cookbook-mcp"
SERVER_VERSION = "0.2.0"
PROTOCOL_VERSION = "2024-11-05"

# JSON-RPC 2.0 error codes
ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL_ERROR = -32603

# Static security audit limits and patterns
MAX_WORKSPACE_FILES = 50
MAX_FILE_BYTES = 256 * 1024
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "dist",
        "build",
    }
)
CONFIG_EXTENSIONS = frozenset(
    {".env", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf"}
)
SKIP_FILENAMES = frozenset({"uv.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml"})

AWS_ACCESS_KEY_RE = re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")
PRIVATE_KEY_HEADER_RE = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")
LANGFUSE_SECRET_RE = re.compile(r"\bsk-lf-[A-Za-z0-9_-]{8,}\b")
ENV_ASSIGNMENT_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
STRUCTURED_ENDPOINT_RE = re.compile(
    r"""["']?(OLLAMA_HOST|MLX_BASE_URL)["']?\s*[:=]\s*["']([^"']+)["']"""
)
KB_ID_FILE_READ_RE = re.compile(
    r"(?:open|Path|read_text|cat|source)\s*\(?[^#\n]*kb_id\.txt", re.IGNORECASE
)

LOCAL_PRESETS_LIST = [
    "mock",
    "ollama",
    "ollama-qwen3",
    "ollama-llama3.2",
    "ollama-deepseek-r1",
    "mlx",
    "mlx-qwen2.5",
    "mlx-deepseek-r1",
]

# ---------------------------------------------------------------------------
# Cookbook Catalog Data (10 Use Cases + 5 Basic Agent Scripts)
# ---------------------------------------------------------------------------

COOKBOOK_USE_CASES: list[dict[str, Any]] = [
    {
        "id": "uc01_web_scraping",
        "title": "Web Scraping",
        "category": "web",
        "summary": "Extract structured article titles and links from Hacker News with an agent.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["http_request", "python_repl", "file_write"],
        "optional_extras": ["tools", "analytics"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc02_stock_analysis",
        "title": "Stock Price Analysis",
        "category": "finance",
        "summary": "Compute moving averages, volatility, and return rates with visual reporting.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["python_repl", "calculator"],
        "optional_extras": ["tools", "analytics"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc03_insurance_claims",
        "title": "Insurance Claims Inspection",
        "category": "enterprise",
        "summary": "Validate claim context against weather data and persist results to DynamoDB.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["http_request", "use_aws"],
        "optional_extras": ["tools"],
        "env_vars": ["STRANDS_MODEL_PRESET", "AWS_DEFAULT_REGION"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": True,
    },
    {
        "id": "uc04_kb_internet_search",
        "title": "Knowledge Base + Internet Search",
        "category": "rag",
        "summary": "Combine Amazon Bedrock Knowledge Base 10-K retrieval with live news aggregation.",
        "source_files": [
            "Strands.ipynb",
            "research_agent_kb_internet.ipynb",
            "advanced_rag_utils.py",
            "cookbook/use_cases.py",
        ],
        "required_tools": ["retrieve", "http_request"],
        "optional_extras": ["tools"],
        "env_vars": ["STRANDS_MODEL_PRESET", "BEDROCK_KB_ID", "AWS_DEFAULT_REGION"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": True,
        "security_note": "Configured via BEDROCK_KB_ID env var; legacy kb_id.txt is forbidden.",
    },
    {
        "id": "uc05_llm_cost_calculator",
        "title": "Custom Python Tools (FinOps Calculator)",
        "category": "finops",
        "summary": "Define custom @tool functions to monitor Bedrock token usage and FinOps cost.",
        "source_files": ["Strands.ipynb", "llm_cost_utils.py", "cookbook/use_cases.py"],
        "required_tools": ["@tool:get_bedrock_token_count", "@tool:estimate_finops_cost"],
        "optional_extras": [],
        "env_vars": ["STRANDS_MODEL_PRESET", "AWS_DEFAULT_REGION"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc06_dataframe_manipulation",
        "title": "DataFrame Manipulation",
        "category": "data",
        "summary": "Transform, aggregate, and summarize tabular datasets with pandas.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["python_repl", "file_write"],
        "optional_extras": ["tools", "analytics"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc07_pyspark_etl",
        "title": "PySpark Data Processing",
        "category": "data",
        "summary": "Orchestrate large-scale tabular ETL transformations and partitioned storage.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["python_repl", "file_write"],
        "optional_extras": ["tools"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc08_ml_churn_pipeline",
        "title": "Machine Learning Pipeline",
        "category": "ml",
        "summary": "Train and evaluate a customer churn prediction pipeline using scikit-learn.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["python_repl", "file_write"],
        "optional_extras": ["tools", "analytics"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc09_multi_agent_finance",
        "title": "Multi-Agent System",
        "category": "multi-agent",
        "summary": "Coordinate specialist financial advisory agents under a router orchestrator.",
        "source_files": ["Strands.ipynb", "cookbook/use_cases.py"],
        "required_tools": ["@tool:specialist_agent", "calculator"],
        "optional_extras": ["tools"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
    {
        "id": "uc10_mcp_integration",
        "title": "MCP Integration",
        "category": "mcp",
        "summary": "Connect Strands agents to stdio MCP servers for documentation and architecture tools.",
        "source_files": [
            "Strands.ipynb",
            "cookbook/use_cases.py",
            "mcp_server/cookbook_mcp_server.py",
        ],
        "required_tools": ["MCPClient", "stdio_client"],
        "optional_extras": [],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
        "requires_aws_for_live": False,
    },
]

BASIC_AGENT_SCRIPTS: list[dict[str, Any]] = [
    {
        "id": "basic_0_main",
        "path": "1-Basic-agent/0_main.py",
        "title": "Basic Synchronous Agent",
        "category": "basic",
        "summary": "Minimal synchronous Strands Agent loaded with a templated system prompt.",
        "required_tools": [],
        "env_vars": ["STRANDS_MODEL_PRESET", "AWS_DEFAULT_REGION"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
    },
    {
        "id": "basic_1_main_streaming",
        "path": "1-Basic-agent/1_main_streaming.py",
        "title": "Streaming Response Agent",
        "category": "basic",
        "summary": "Async streaming Strands Agent execution.",
        "required_tools": [],
        "env_vars": ["STRANDS_MODEL_PRESET", "AWS_DEFAULT_REGION"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
    },
    {
        "id": "basic_2_main_python_repl",
        "path": "1-Basic-agent/2_main_python_repl.py",
        "title": "Python REPL Tool Agent",
        "category": "basic",
        "summary": "Strands Agent wired with the python_repl tool (use opt-in tool consent).",
        "required_tools": ["python_repl"],
        "env_vars": ["STRANDS_MODEL_PRESET", "BYPASS_TOOL_CONSENT"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
    },
    {
        "id": "basic_3_main_calculator",
        "path": "1-Basic-agent/3_main_calculator.py",
        "title": "Calculator Tool Agent",
        "category": "basic",
        "summary": "Strands Agent using the built-in calculator tool for financial growth math.",
        "required_tools": ["calculator"],
        "env_vars": ["STRANDS_MODEL_PRESET"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
    },
    {
        "id": "basic_4_main_python_repl_calculator",
        "path": "1-Basic-agent/4_main_python_repl_calculator.py",
        "title": "Multi-Tool Agent (Python REPL + Calculator)",
        "category": "basic",
        "summary": "Combined ROI calculation and statistical analysis with two built-in tools.",
        "required_tools": ["python_repl", "calculator"],
        "env_vars": ["STRANDS_MODEL_PRESET", "BYPASS_TOOL_CONSENT"],
        "offline_supported": True,
        "local_presets": ["mock", "ollama", "mlx"],
    },
]

# ---------------------------------------------------------------------------
# Model Presets Catalog
# ---------------------------------------------------------------------------

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "mock": {
        "provider": "mock",
        "model_id": "mock-strands-offline",
        "endpoint": None,
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync",
        "description": "Zero-account, zero-network deterministic offline mock preset for smoke tests and CI.",
    },
    "ollama": {
        "provider": "ollama",
        "model_id": "qwen3:8b",
        "endpoint": "http://127.0.0.1:11434",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra ollama",
        "description": "Default local Ollama preset (Qwen3 8B on loopback 127.0.0.1:11434).",
    },
    "ollama-qwen3": {
        "provider": "ollama",
        "model_id": "qwen3:8b",
        "endpoint": "http://127.0.0.1:11434",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra ollama",
        "description": "Local Ollama running Qwen3 8B with tool-calling support.",
    },
    "ollama-llama3.2": {
        "provider": "ollama",
        "model_id": "llama3.2:latest",
        "endpoint": "http://127.0.0.1:11434",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra ollama",
        "description": "Lightweight local Ollama preset running Llama 3.2.",
    },
    "ollama-deepseek-r1": {
        "provider": "ollama",
        "model_id": "deepseek-r1:8b",
        "endpoint": "http://127.0.0.1:11434",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra ollama",
        "description": "Local Ollama reasoning model preset running DeepSeek-R1 8B.",
    },
    "mlx": {
        "provider": "mlx",
        "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "endpoint": "http://127.0.0.1:8080/v1",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra mlx",
        "description": "Default Apple Silicon MLX OpenAI-compatible server preset (mlx_lm.server).",
    },
    "mlx-qwen2.5": {
        "provider": "mlx",
        "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "endpoint": "http://127.0.0.1:8080/v1",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra mlx",
        "description": "Apple Silicon MLX preset serving Qwen2.5-7B-Instruct-4bit on loopback.",
    },
    "mlx-deepseek-r1": {
        "provider": "mlx",
        "model_id": "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
        "endpoint": "http://127.0.0.1:8080/v1",
        "local": True,
        "requires_aws": False,
        "supports_extended_thinking": False,
        "install_hint": "uv sync --extra mlx",
        "description": "Apple Silicon MLX reasoning preset serving DeepSeek-R1-Distill-Qwen-7B-4bit.",
    },
    "bedrock": {
        "provider": "bedrock",
        "model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": True,
        "thinking_beta": "interleaved-thinking-2025-05-14",
        "install_hint": "uv sync",
        "description": "Default Amazon Bedrock preset (Claude Sonnet 4 cross-region profile).",
    },
    "bedrock-claude-4": {
        "provider": "bedrock",
        "model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": True,
        "thinking_beta": "interleaved-thinking-2025-05-14",
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Claude Sonnet 4 with optional interleaved extended thinking.",
    },
    "bedrock-claude-3.7": {
        "provider": "bedrock",
        "model_id": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": True,
        "thinking_beta": None,
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Claude 3.7 Sonnet with optional extended thinking.",
    },
    "bedrock-claude-haiku": {
        "provider": "bedrock",
        "model_id": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": False,
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Claude 3.5 Haiku low-cost fast inference preset.",
    },
    "bedrock-nova-pro": {
        "provider": "bedrock",
        "model_id": "us.amazon.nova-pro-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": False,
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Nova Pro balanced multimodal model preset.",
    },
    "bedrock-nova-lite": {
        "provider": "bedrock",
        "model_id": "us.amazon.nova-lite-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": False,
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Nova Lite cost-optimized multimodal model preset.",
    },
    "bedrock-nova-micro": {
        "provider": "bedrock",
        "model_id": "us.amazon.nova-micro-v1:0",
        "endpoint": None,
        "local": False,
        "requires_aws": True,
        "supports_extended_thinking": False,
        "install_hint": "uv sync",
        "description": "Amazon Bedrock Nova Micro ultra-low-cost text-only model preset.",
    },
}

# ---------------------------------------------------------------------------
# Published Bedrock On-Demand List-Price Assumptions (USD per 1M tokens)
# ---------------------------------------------------------------------------

PRICING_DISCLAIMER = (
    "Prices are published AWS Bedrock US on-demand list-price assumptions (USD per 1M tokens) "
    "for planning only and may differ by region, cross-region inference profile, prompt caching, "
    "batch tier, or provisioned throughput. Local preset $0.00 reflects API token billing only "
    "and excludes local hardware amortization, electricity, and host operations. No latency or "
    "throughput figures are estimated or fabricated; measure timings on your target environment."
)

BEDROCK_PRICING_TABLE: dict[str, dict[str, Any]] = {
    "us.anthropic.claude-sonnet-4-20250514-v1:0": {
        "display_name": "Claude Sonnet 4",
        "preset_alias": "bedrock-claude-4",
        "input_usd_per_1m": 3.00,
        "output_usd_per_1m": 15.00,
    },
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": {
        "display_name": "Claude 3.7 Sonnet",
        "preset_alias": "bedrock-claude-3.7",
        "input_usd_per_1m": 3.00,
        "output_usd_per_1m": 15.00,
    },
    "us.anthropic.claude-3-5-sonnet-20241022-v2:0": {
        "display_name": "Claude 3.5 Sonnet v2",
        "preset_alias": None,
        "input_usd_per_1m": 3.00,
        "output_usd_per_1m": 15.00,
    },
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": {
        "display_name": "Claude 3.5 Haiku",
        "preset_alias": "bedrock-claude-haiku",
        "input_usd_per_1m": 0.80,
        "output_usd_per_1m": 4.00,
    },
    "us.amazon.nova-pro-v1:0": {
        "display_name": "Amazon Nova Pro",
        "preset_alias": "bedrock-nova-pro",
        "input_usd_per_1m": 0.80,
        "output_usd_per_1m": 3.20,
    },
    "us.amazon.nova-lite-v1:0": {
        "display_name": "Amazon Nova Lite",
        "preset_alias": "bedrock-nova-lite",
        "input_usd_per_1m": 0.06,
        "output_usd_per_1m": 0.24,
    },
    "us.amazon.nova-micro-v1:0": {
        "display_name": "Amazon Nova Micro",
        "preset_alias": "bedrock-nova-micro",
        "input_usd_per_1m": 0.035,
        "output_usd_per_1m": 0.14,
    },
}


# ---------------------------------------------------------------------------
# Strict Loopback & URL Security Validators
# ---------------------------------------------------------------------------


def validate_loopback_url(url: str) -> tuple[bool, str, str | None]:
    """Enforce strict loopback-only URL validation for local Ollama/MLX endpoints.

    Allows only http/https without userinfo whose host is literally `localhost`
    or an IPv4/IPv6 loopback address (`127.0.0.0/8` or `::1`).
    Rejects metadata IPs (169.254.169.254), unspecified addresses (0.0.0.0, ::),
    LAN/private IPs, external hostnames, credentials in URLs, and non-HTTP schemes.

    Returns:
        (is_valid, reason_message, normalized_host_or_none)
    """
    if not isinstance(url, str) or not url.strip():
        return False, "Endpoint URL must be a non-empty string.", None
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        return False, "Endpoint URL must not contain whitespace or control characters.", None

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return (
            False,
            f"Loopback guard rejected scheme '{parsed.scheme or '<empty>'}': only http/https allowed.",
            None,
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return (
            False,
            "Loopback guard rejected embedded credentials (user:pass@) in endpoint URL.",
            None,
        )

    if parsed.query or parsed.fragment:
        return (
            False,
            "Loopback guard rejected query string or fragment in local endpoint URL.",
            None,
        )

    try:
        port = parsed.port
    except ValueError:
        return False, "Loopback guard rejected invalid port in endpoint URL.", None
    if port is not None and port == 0:
        return False, "Loopback guard rejected port 0 in endpoint URL.", None

    host = parsed.hostname
    if not host:
        return False, "Loopback guard rejected URL with missing hostname.", None

    host_lower = host.lower()
    if host_lower == "localhost":
        return True, "Strict loopback verified (localhost).", host_lower

    try:
        ip_obj = ipaddress.ip_address(host_lower)
    except ValueError:
        return (
            False,
            (
                f"Loopback guard rejected non-loopback host '{host}': "
                "only localhost, 127.0.0.0/8, or ::1 are permitted."
            ),
            None,
        )

    if ip_obj.is_loopback and not ip_obj.is_unspecified and not ip_obj.is_link_local:
        return True, f"Strict loopback verified ({ip_obj}).", str(ip_obj)

    return (
        False,
        (
            f"Loopback guard rejected non-loopback IP '{ip_obj}': "
            "only 127.0.0.0/8 or ::1 are permitted."
        ),
        None,
    )


def _validate_telemetry_endpoint(url: str) -> tuple[bool, bool, str]:
    """Validate an OTLP or Langfuse endpoint URL.

    - Plaintext `http://` MUST satisfy strict loopback (`localhost`, `127.0.0.0/8`, `::1`).
    - `https://` allows loopback or public HTTPS hosts, while still rejecting credentials,
      whitespace/control characters, unspecified IPs (0.0.0.0, ::), and link-local/metadata
      IPs (169.254.0.0/16, fe80::/10).

    Returns:
        (is_valid, is_loopback, reason)
    """
    if not isinstance(url, str) or not url.strip():
        return False, False, "Telemetry endpoint must be a non-empty string."
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        return False, False, "Telemetry endpoint must not contain whitespace or control characters."

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return (
            False,
            False,
            f"Unsupported telemetry URL scheme '{parsed.scheme or '<empty>'}': use http or https.",
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False, False, "Telemetry endpoint must not contain embedded user:pass@ credentials."

    try:
        port = parsed.port
    except ValueError:
        return False, False, "Telemetry endpoint contains an invalid port."
    if port is not None and port == 0:
        return False, False, "Telemetry endpoint must not use port 0."

    if parsed.query or parsed.fragment:
        return False, False, "Telemetry endpoint must not include query strings or fragments."

    host = parsed.hostname
    if not host:
        return False, False, "Telemetry endpoint is missing a hostname."

    is_loopback, loopback_reason, _ = validate_loopback_url(url)
    if is_loopback:
        return True, True, loopback_reason

    if scheme == "http":
        return (
            False,
            False,
            (
                f"Plaintext http:// telemetry endpoint must target loopback only; "
                f"rejected host '{host}'. Use localhost/127.0.0.1/[::1] or https://."
            ),
        )

    # For remote https://, still block unspecified, link-local (metadata), and multicast IPs.
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return True, False, f"HTTPS remote endpoint '{host}' accepted (non-loopback)."

    if ip_obj.is_unspecified or ip_obj.is_link_local or ip_obj.is_multicast:
        return (
            False,
            False,
            f"Rejected unsafe telemetry IP '{ip_obj}' (unspecified/link-local/metadata).",
        )

    return True, False, f"HTTPS endpoint '{ip_obj}' accepted (non-loopback)."


def _redact_secret(value: str) -> str:
    """Mask sensitive token values before returning audit findings."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}****{value[-4:]}"


# ---------------------------------------------------------------------------
# Catalog & Resource Builders
# ---------------------------------------------------------------------------


def build_recipes_catalog() -> dict[str, Any]:
    """Build the full JSON catalog of cookbook use cases and basic scripts."""
    categories = sorted(
        {uc["category"] for uc in COOKBOOK_USE_CASES}
        | {sc["category"] for sc in BASIC_AGENT_SCRIPTS}
    )
    return {
        "cookbook": "strands-bedrock-agents-cookbook",
        "version": SERVER_VERSION,
        "categories": categories,
        "supported_presets": list(MODEL_PRESETS.keys()),
        "use_cases": COOKBOOK_USE_CASES,
        "basic_agent_scripts": BASIC_AGENT_SCRIPTS,
        "counts": {
            "use_cases": len(COOKBOOK_USE_CASES),
            "basic_agent_scripts": len(BASIC_AGENT_SCRIPTS),
            "total": len(COOKBOOK_USE_CASES) + len(BASIC_AGENT_SCRIPTS),
        },
    }


def build_pricing_assumptions() -> dict[str, Any]:
    """Build the FinOps published list-price assumptions resource payload."""
    bedrock_models = [
        {
            "model_id": model_id,
            "display_name": info["display_name"],
            "preset_alias": info["preset_alias"],
            "input_usd_per_1m": info["input_usd_per_1m"],
            "output_usd_per_1m": info["output_usd_per_1m"],
        }
        for model_id, info in BEDROCK_PRICING_TABLE.items()
    ]
    local_models = [
        {
            "preset": preset_name,
            "provider": MODEL_PRESETS[preset_name]["provider"],
            "default_model_id": MODEL_PRESETS[preset_name]["model_id"],
            "api_input_usd_per_1m": 0.0,
            "api_output_usd_per_1m": 0.0,
            "billing_note": "API token cost is $0.00; excludes local hardware and electricity.",
        }
        for preset_name in LOCAL_PRESETS_LIST
    ]
    return {
        "pricing_basis": "published_list_price_assumption",
        "currency": "USD",
        "unit": "usd_per_1m_tokens",
        "bedrock_models": bedrock_models,
        "local_presets": local_models,
        "disclaimer": PRICING_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Tool Handlers (return tuple[dict[str, Any], bool] -> (payload, is_error))
# ---------------------------------------------------------------------------


def tool_list_cookbook_recipes(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tool 1: List all 10 Strands cookbook use cases + 1-Basic-agent scripts."""
    category = arguments.get("category")
    offline_only = arguments.get("offline_only", False)

    if category is not None and not isinstance(category, str):
        return {"error": "'category' must be a string when provided."}, True
    if not isinstance(offline_only, bool):
        return {"error": "'offline_only' must be a boolean when provided."}, True

    normalized_category = category.strip().lower() if isinstance(category, str) and category.strip() else None

    use_cases = list(COOKBOOK_USE_CASES)
    basic_scripts = list(BASIC_AGENT_SCRIPTS)

    if normalized_category is not None:
        use_cases = [uc for uc in use_cases if uc["category"] == normalized_category]
        basic_scripts = [sc for sc in basic_scripts if sc["category"] == normalized_category]

    if offline_only:
        use_cases = [uc for uc in use_cases if uc["offline_supported"]]
        basic_scripts = [sc for sc in basic_scripts if sc["offline_supported"]]

    all_categories = sorted(
        {uc["category"] for uc in COOKBOOK_USE_CASES}
        | {sc["category"] for sc in BASIC_AGENT_SCRIPTS}
    )

    return (
        {
            "filters_applied": {
                "category": normalized_category,
                "offline_only": offline_only,
            },
            "available_categories": all_categories,
            "use_cases": use_cases,
            "basic_agent_scripts": basic_scripts,
            "total_use_cases": len(use_cases),
            "total_basic_scripts": len(basic_scripts),
            "total_recipes": len(use_cases) + len(basic_scripts),
        },
        False,
    )


def _render_preset_snippet(
    preset_name: str,
    provider: str,
    model_id: str,
    endpoint: str | None,
    extended_thinking: bool,
    thinking_beta: str | None,
) -> str:
    """Render a Strands Agents SDK 1.x Python snippet for the selected preset."""
    if provider == "mock":
        return (
            "import os\n"
            'os.environ["STRANDS_MODEL_PRESET"] = "mock"\n\n'
            "# Zero-account offline mock preset (no cloud credentials or network required)\n"
            "from cookbook.presets import create_model\n"
            "from strands import Agent\n\n"
            'agent = Agent(model=create_model("mock"))\n'
            'print(agent("Summarize Strands Agents SDK in one sentence."))'
        )

    if provider == "ollama":
        return (
            "from strands import Agent\n"
            "from strands.models.ollama import OllamaModel\n\n"
            "model = OllamaModel(\n"
            f"    host={endpoint!r},\n"
            f"    model_id={model_id!r},\n"
            ")\n"
            "agent = Agent(model=model)\n"
            'print(agent("Explain Strands tool calling in 3 bullet points."))'
        )

    if provider == "mlx":
        return (
            "from strands import Agent\n"
            "from strands.models.openai import OpenAIModel\n\n"
            "model = OpenAIModel(\n"
            "    client_args={\n"
            f"        'base_url': {endpoint!r},\n"
            "        'api_key': 'mlx-local',\n"
            "    },\n"
            f"    model_id={model_id!r},\n"
            ")\n"
            "agent = Agent(model=model)\n"
            'print(agent("Explain Strands tool calling in 3 bullet points."))'
        )

    # Bedrock provider
    extra_lines = ""
    if extended_thinking:
        fields: dict[str, Any] = {"thinking": {"type": "enabled", "budget_tokens": 4096}}
        if thinking_beta:
            fields["anthropic_beta"] = [thinking_beta]
        extra_lines = f"    additional_request_fields={fields!r},\n"

    endpoint_line = f"    endpoint_url={endpoint!r},\n" if endpoint else ""
    return (
        "from strands import Agent\n"
        "from strands.models.bedrock import BedrockModel\n\n"
        "model = BedrockModel(\n"
        f"    model_id={model_id!r},\n"
        '    region_name="us-west-2",\n'
        f"{endpoint_line}"
        f"{extra_lines}"
        ")\n"
        "agent = Agent(model=model)\n"
        'print(agent("Explain Amazon Bedrock Agents with Strands SDK."))'
    )


def tool_get_model_preset_config(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tool 2: Resolve a model preset with strict loopback URL enforcement for Ollama/MLX."""
    preset = arguments.get("preset")
    endpoint = arguments.get("endpoint")
    model_id_override = arguments.get("model_id")
    extended_thinking = arguments.get("extended_thinking", False)

    if not isinstance(preset, str) or not preset.strip():
        return {
            "error": "'preset' is required and must be a non-empty string.",
            "supported_presets": list(MODEL_PRESETS.keys()),
        }, True

    preset_key = preset.strip().lower()
    if preset_key not in MODEL_PRESETS:
        return {
            "error": f"Unknown model preset '{preset}'.",
            "supported_presets": list(MODEL_PRESETS.keys()),
        }, True

    if endpoint is not None and not isinstance(endpoint, str):
        return {"error": "'endpoint' must be a string when provided."}, True
    if model_id_override is not None and (
        not isinstance(model_id_override, str) or not model_id_override.strip()
    ):
        return {"error": "'model_id' must be a non-empty string when provided."}, True
    if not isinstance(extended_thinking, bool):
        return {"error": "'extended_thinking' must be a boolean when provided."}, True

    spec = MODEL_PRESETS[preset_key]
    provider = spec["provider"]
    effective_model_id = (
        model_id_override.strip() if isinstance(model_id_override, str) else spec["model_id"]
    )
    effective_endpoint = endpoint.strip() if endpoint is not None else spec["endpoint"]

    notes: list[str] = []

    if provider in ("ollama", "mlx"):
        is_valid, reason, host = validate_loopback_url(effective_endpoint or "")
        if not is_valid:
            return (
                {
                    "error": reason,
                    "preset": preset_key,
                    "provider": provider,
                    "loopback_validation": {
                        "enforced": True,
                        "valid": False,
                        "endpoint": effective_endpoint,
                        "host": host,
                        "reason": reason,
                    },
                },
                True,
            )
        loopback_validation: dict[str, Any] = {
            "enforced": True,
            "valid": True,
            "endpoint": effective_endpoint,
            "host": host,
            "reason": reason,
        }
        if provider == "ollama":
            env_vars = {
                "STRANDS_MODEL_PRESET": preset_key,
                "OLLAMA_HOST": effective_endpoint,
                "OLLAMA_MODEL": effective_model_id,
            }
        else:
            env_vars = {
                "STRANDS_MODEL_PRESET": preset_key,
                "MLX_BASE_URL": effective_endpoint,
                "MLX_MODEL": effective_model_id,
            }
        if extended_thinking:
            notes.append(
                "Bedrock-style extended_thinking request fields do not apply to local Ollama/MLX presets."
            )
    elif provider == "mock":
        loopback_validation = {
            "enforced": False,
            "valid": True,
            "endpoint": None,
            "host": None,
            "reason": "Offline mock preset makes zero network calls.",
        }
        env_vars = {"STRANDS_MODEL_PRESET": "mock"}
        effective_endpoint = None
    else:
        # Bedrock
        if effective_endpoint is not None:
            parsed = urlsplit(effective_endpoint)
            if (
                parsed.scheme.lower() != "https"
                or parsed.username is not None
                or parsed.password is not None
                or "@" in parsed.netloc
                or not parsed.hostname
            ):
                return (
                    {
                        "error": (
                            "Bedrock custom endpoint must use https:// with a valid hostname "
                            "and no embedded credentials."
                        ),
                        "preset": preset_key,
                        "provider": provider,
                    },
                    True,
                )
        loopback_validation = {
            "enforced": False,
            "valid": True,
            "endpoint": effective_endpoint,
            "host": urlsplit(effective_endpoint).hostname if effective_endpoint else None,
            "reason": "Cloud Amazon Bedrock preset; strict loopback guard applies to local ollama/mlx presets.",
        }
        env_vars = {
            "STRANDS_MODEL_PRESET": preset_key,
            "AWS_DEFAULT_REGION": "us-west-2",
        }
        if extended_thinking and not spec["supports_extended_thinking"]:
            notes.append(
                f"Preset '{preset_key}' does not natively support Anthropic extended thinking; "
                "use 'bedrock-claude-4' or 'bedrock-claude-3.7'."
            )

    snippet = _render_preset_snippet(
        preset_name=preset_key,
        provider=provider,
        model_id=effective_model_id,
        endpoint=effective_endpoint,
        extended_thinking=bool(extended_thinking and spec["supports_extended_thinking"]),
        thinking_beta=spec.get("thinking_beta"),
    )

    return (
        {
            "preset": preset_key,
            "provider": provider,
            "model_id": effective_model_id,
            "endpoint": effective_endpoint,
            "local": spec["local"],
            "requires_aws": spec["requires_aws"],
            "extended_thinking_enabled": bool(
                extended_thinking and spec["supports_extended_thinking"]
            ),
            "description": spec["description"],
            "install_hint": spec["install_hint"],
            "env_vars": env_vars,
            "loopback_validation": loopback_validation,
            "python_snippet": snippet,
            "notes": notes,
        },
        False,
    )


def _resolve_bedrock_pricing_model(bedrock_model_id: str) -> str | None:
    """Resolve a Bedrock model ID, unprefixed ID, or preset alias to a pricing table key."""
    candidate = bedrock_model_id.strip()
    if candidate in BEDROCK_PRICING_TABLE:
        return candidate
    if f"us.{candidate}" in BEDROCK_PRICING_TABLE:
        return f"us.{candidate}"
    lowered = candidate.lower()
    if lowered in MODEL_PRESETS and MODEL_PRESETS[lowered]["provider"] == "bedrock":
        resolved = MODEL_PRESETS[lowered]["model_id"]
        if resolved in BEDROCK_PRICING_TABLE:
            return resolved
    return None


def tool_estimate_finops_cost(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tool 3: Estimate Bedrock vs local ($0.00 API token cost) FinOps breakdown."""
    input_tokens = arguments.get("input_tokens")
    output_tokens = arguments.get("output_tokens")
    bedrock_model_id = arguments.get(
        "bedrock_model_id", "us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    local_preset = arguments.get("local_preset", "ollama-qwen3")
    monthly_runs = arguments.get("monthly_runs", 1000)

    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens < 0:
        return {"error": "'input_tokens' must be a non-negative integer."}, True
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or output_tokens < 0:
        return {"error": "'output_tokens' must be a non-negative integer."}, True
    if isinstance(monthly_runs, bool) or not isinstance(monthly_runs, int) or monthly_runs < 1:
        return {"error": "'monthly_runs' must be an integer >= 1."}, True
    if not isinstance(bedrock_model_id, str) or not bedrock_model_id.strip():
        return {"error": "'bedrock_model_id' must be a non-empty string."}, True
    if not isinstance(local_preset, str) or local_preset.strip().lower() not in LOCAL_PRESETS_LIST:
        return (
            {
                "error": f"Unknown local preset '{local_preset}'.",
                "supported_local_presets": LOCAL_PRESETS_LIST,
            },
            True,
        )

    resolved_model_id = _resolve_bedrock_pricing_model(bedrock_model_id)
    if resolved_model_id is None:
        return (
            {
                "error": f"No published list-price assumption entry for '{bedrock_model_id}'.",
                "supported_bedrock_models": list(BEDROCK_PRICING_TABLE.keys()),
            },
            True,
        )

    pricing = BEDROCK_PRICING_TABLE[resolved_model_id]
    input_cost_per_run = (input_tokens / 1_000_000) * pricing["input_usd_per_1m"]
    output_cost_per_run = (output_tokens / 1_000_000) * pricing["output_usd_per_1m"]
    total_per_run = input_cost_per_run + output_cost_per_run
    monthly_bedrock_cost = total_per_run * monthly_runs
    annual_bedrock_cost = monthly_bedrock_cost * 12

    local_preset_key = local_preset.strip().lower()

    return (
        {
            "pricing_basis": "published_list_price_assumption",
            "currency": "USD",
            "usage_inputs": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "monthly_runs": monthly_runs,
            },
            "bedrock": {
                "model_id": resolved_model_id,
                "display_name": pricing["display_name"],
                "assumed_input_usd_per_1m": pricing["input_usd_per_1m"],
                "assumed_output_usd_per_1m": pricing["output_usd_per_1m"],
                "input_cost_per_run_usd": round(input_cost_per_run, 8),
                "output_cost_per_run_usd": round(output_cost_per_run, 8),
                "total_cost_per_run_usd": round(total_per_run, 8),
                "projected_monthly_cost_usd": round(monthly_bedrock_cost, 4),
                "projected_annual_cost_usd": round(annual_bedrock_cost, 4),
            },
            "local": {
                "preset": local_preset_key,
                "provider": MODEL_PRESETS[local_preset_key]["provider"],
                "model_id": MODEL_PRESETS[local_preset_key]["model_id"],
                "api_token_cost_per_run_usd": 0.0,
                "projected_monthly_api_token_cost_usd": 0.0,
                "projected_annual_api_token_cost_usd": 0.0,
            },
            "comparison": {
                "savings_per_run_api_usd": round(total_per_run, 8),
                "projected_monthly_api_savings_usd": round(monthly_bedrock_cost, 4),
                "projected_annual_api_savings_usd": round(annual_bedrock_cost, 4),
            },
            "disclaimer": PRICING_DISCLAIMER,
        },
        False,
    )


def tool_generate_telemetry_config(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tool 4: Generate Strands 1.x StrandsTelemetry snippet and env checklist."""
    target = arguments.get("target")
    service_name = arguments.get("service_name", "strands-bedrock-agents-cookbook")
    endpoint = arguments.get("endpoint")

    if not isinstance(target, str) or target.strip().lower() not in ("console", "otlp", "langfuse"):
        return (
            {
                "error": "'target' must be one of: 'console', 'otlp', 'langfuse'.",
                "supported_targets": ["console", "otlp", "langfuse"],
            },
            True,
        )
    if (
        not isinstance(service_name, str)
        or not service_name.strip()
        or any(ch.isspace() or ord(ch) < 32 for ch in service_name)
    ):
        return {
            "error": "'service_name' must be a non-empty string with no whitespace or control characters."
        }, True
    if endpoint is not None and not isinstance(endpoint, str):
        return {"error": "'endpoint' must be a string when provided."}, True

    target_key = target.strip().lower()
    svc = service_name.strip()

    if target_key == "console":
        snippet = (
            "import os\n"
            f'os.environ.setdefault("OTEL_SERVICE_NAME", {svc!r})\n\n'
            "from strands import Agent\n"
            "from strands.telemetry import StrandsTelemetry\n\n"
            "telemetry = StrandsTelemetry().setup_console_exporter()\n"
            "agent = Agent()\n"
            'agent("Trace this prompt to stdout console spans.")'
        )
        return (
            {
                "target": "console",
                "service_name": svc,
                "endpoint": None,
                "install_hint": "uv sync --extra otel",
                "env_vars": {"OTEL_SERVICE_NAME": svc},
                "loopback_validation": {
                    "enforced": False,
                    "valid": True,
                    "is_loopback": False,
                    "reason": "Console exporter writes spans locally without network egress.",
                },
                "python_snippet": snippet,
                "security_notes": [
                    "Console exporter prints span attributes locally; do not log secrets in prompts."
                ],
            },
            False,
        )

    if target_key == "otlp":
        effective_endpoint = (
            endpoint.strip() if endpoint is not None else "http://127.0.0.1:4318"
        )
        is_valid, is_loopback, reason = _validate_telemetry_endpoint(effective_endpoint)
        if not is_valid:
            return (
                {
                    "error": reason,
                    "target": "otlp",
                    "endpoint": effective_endpoint,
                    "loopback_validation": {
                        "enforced": True,
                        "valid": False,
                        "is_loopback": False,
                        "reason": reason,
                    },
                },
                True,
            )

        snippet = (
            "import os\n"
            f'os.environ.setdefault("OTEL_SERVICE_NAME", {svc!r})\n'
            f'os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", {effective_endpoint!r})\n\n'
            "from strands import Agent\n"
            "from strands.telemetry import StrandsTelemetry\n\n"
            "telemetry = StrandsTelemetry().setup_otlp_exporter()\n"
            "agent = Agent()\n"
            'agent("Trace this run to the configured OTLP collector.")'
        )
        return (
            {
                "target": "otlp",
                "service_name": svc,
                "endpoint": effective_endpoint,
                "install_hint": "uv sync --extra otel",
                "env_vars": {
                    "OTEL_SERVICE_NAME": svc,
                    "OTEL_EXPORTER_OTLP_ENDPOINT": effective_endpoint,
                    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
                    "OTEL_EXPORTER_OTLP_HEADERS": "<OPTIONAL_HEADER_KEY=PLACEHOLDER_VALUE>",
                },
                "loopback_validation": {
                    "enforced": True,
                    "valid": True,
                    "is_loopback": is_loopback,
                    "reason": reason,
                },
                "python_snippet": snippet,
                "security_notes": [
                    "Plaintext http:// OTLP endpoints are restricted to loopback (localhost/127.0.0.0/8/::1).",
                    "Use https:// for remote collectors and keep auth headers in environment variables.",
                ],
            },
            False,
        )

    # Langfuse OTLP target
    effective_host = (
        endpoint.strip().rstrip("/") if endpoint is not None else "https://cloud.langfuse.com"
    )
    is_valid, is_loopback, reason = _validate_telemetry_endpoint(effective_host)
    if not is_valid:
        return (
            {
                "error": reason,
                "target": "langfuse",
                "endpoint": effective_host,
                "loopback_validation": {
                    "enforced": True,
                    "valid": False,
                    "is_loopback": False,
                    "reason": reason,
                },
            },
            True,
        )

    otlp_endpoint = f"{effective_host}/api/public/otel"
    snippet = (
        "import base64\n"
        "import os\n\n"
        "from strands import Agent\n"
        "from strands.telemetry import StrandsTelemetry\n\n"
        f'os.environ.setdefault("OTEL_SERVICE_NAME", {svc!r})\n'
        'public_key = os.environ["LANGFUSE_PUBLIC_KEY"]\n'
        'secret_key = os.environ["LANGFUSE_SECRET_KEY"]\n'
        f'langfuse_host = os.environ.get("LANGFUSE_HOST", {effective_host!r}).rstrip("/")\n'
        'auth_token = base64.b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode("ascii")\n'
        'os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"{langfuse_host}/api/public/otel"\n'
        'os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"Authorization=Basic {auth_token}"\n\n'
        "telemetry = StrandsTelemetry().setup_otlp_exporter()\n"
        "agent = Agent()\n"
        'agent("Trace this run to Langfuse via OpenTelemetry.")'
    )
    return (
        {
            "target": "langfuse",
            "service_name": svc,
            "endpoint": otlp_endpoint,
            "langfuse_host": effective_host,
            "install_hint": "uv sync --extra otel",
            "env_vars": {
                "OTEL_SERVICE_NAME": svc,
                "LANGFUSE_HOST": effective_host,
                "LANGFUSE_PUBLIC_KEY": "<YOUR_LANGFUSE_PUBLIC_KEY>",
                "LANGFUSE_SECRET_KEY": "<YOUR_LANGFUSE_SECRET_KEY>",
                "OTEL_EXPORTER_OTLP_ENDPOINT": otlp_endpoint,
            },
            "loopback_validation": {
                "enforced": True,
                "valid": True,
                "is_loopback": is_loopback,
                "reason": reason,
            },
            "python_snippet": snippet,
            "security_notes": [
                "Replace placeholder keys via local .env or secret manager; never commit real keys.",
                "Self-hosted http:// Langfuse instances must bind to loopback only.",
            ],
        },
        False,
    )


def _scan_text_for_security_findings(text: str, source_label: str) -> list[dict[str, Any]]:
    """Run static security checks on env text or a small text config file."""
    findings: list[dict[str, Any]] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        is_comment = stripped.startswith("#")

        # 1. Hardcoded AWS Access Keys (check even in comments — leaked keys are still secrets)
        for match in AWS_ACCESS_KEY_RE.finditer(raw_line):
            findings.append(
                {
                    "rule": "hardcoded_aws_access_key",
                    "severity": "critical",
                    "source": source_label,
                    "line": line_no,
                    "detail": (
                        f"Hardcoded AWS access key pattern detected "
                        f"({_redact_secret(match.group(0))}). Use IAM roles or AWS profiles."
                    ),
                }
            )

        # 2. Private key headers
        if PRIVATE_KEY_HEADER_RE.search(raw_line):
            findings.append(
                {
                    "rule": "private_key_material",
                    "severity": "critical",
                    "source": source_label,
                    "line": line_no,
                    "detail": "Private key PEM header detected in configuration text.",
                }
            )

        # 3. Real Langfuse secret keys
        for match in LANGFUSE_SECRET_RE.finditer(raw_line):
            findings.append(
                {
                    "rule": "hardcoded_langfuse_secret",
                    "severity": "critical",
                    "source": source_label,
                    "line": line_no,
                    "detail": (
                        f"Hardcoded Langfuse secret key detected "
                        f"({_redact_secret(match.group(0))}). Store in untracked .env or vault."
                    ),
                }
            )

        if is_comment:
            continue

        # 4. Forbidden kb_id.txt reads or active config references
        if KB_ID_FILE_READ_RE.search(raw_line):
            findings.append(
                {
                    "rule": "forbidden_kb_id_read",
                    "severity": "high",
                    "source": source_label,
                    "line": line_no,
                    "detail": "Direct read of forbidden kb_id.txt detected; use BEDROCK_KB_ID env var.",
                }
            )
        elif "kb_id.txt" in raw_line.lower():
            findings.append(
                {
                    "rule": "forbidden_kb_id_reference",
                    "severity": "high",
                    "source": source_label,
                    "line": line_no,
                    "detail": "Active reference to forbidden kb_id.txt detected; use BEDROCK_KB_ID env var.",
                }
            )

        # 5. Non-loopback OLLAMA_HOST / MLX_BASE_URL (.env KEY=VALUE or JSON/TOML/YAML)
        checked_endpoint_key = False
        assign = ENV_ASSIGNMENT_RE.match(raw_line)
        if assign:
            key, val = assign.group(1), assign.group(2).strip()
            if val and val[0] in ("'", '"') and len(val) >= 2 and val[-1] == val[0]:
                val = val[1:-1].strip()
            else:
                val = val.split("#", 1)[0].strip()

            if key in ("OLLAMA_HOST", "MLX_BASE_URL") and val:
                checked_endpoint_key = True
                is_valid, reason, _ = validate_loopback_url(val)
                if not is_valid:
                    findings.append(
                        {
                            "rule": "non_loopback_local_endpoint",
                            "severity": "high",
                            "source": source_label,
                            "line": line_no,
                            "detail": f"{key} failed loopback guard: {reason}",
                        }
                    )

        if not checked_endpoint_key:
            for ep_match in STRUCTURED_ENDPOINT_RE.finditer(raw_line):
                key, val = ep_match.group(1), ep_match.group(2).strip()
                if val:
                    is_valid, reason, _ = validate_loopback_url(val)
                    if not is_valid:
                        findings.append(
                            {
                                "rule": "non_loopback_local_endpoint",
                                "severity": "high",
                                "source": source_label,
                                "line": line_no,
                                "detail": f"{key} failed loopback guard: {reason}",
                            }
                        )

    return findings


def _is_scannable_config_file(path: Path) -> bool:
    """Return True for small text configuration files and forbidden kb_id.txt."""
    name = path.name
    if name in SKIP_FILENAMES:
        return False
    if name == "kb_id.txt":
        return True
    if name == ".env" or name.startswith(".env."):
        return True
    return path.suffix.lower() in CONFIG_EXTENSIONS


def tool_check_cookbook_env_security(arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tool 5: Read-only static security audit for env text and/or workspace configs."""
    env_text = arguments.get("env_text")
    workspace_path = arguments.get("workspace_path")

    if env_text is None and workspace_path is None:
        return (
            {
                "error": "Provide at least one of 'env_text' or 'workspace_path'.",
            },
            True,
        )
    if env_text is not None and not isinstance(env_text, str):
        return {"error": "'env_text' must be a string when provided."}, True
    if workspace_path is not None and (
        not isinstance(workspace_path, str) or not workspace_path.strip()
    ):
        return {"error": "'workspace_path' must be a non-empty string when provided."}, True

    findings: list[dict[str, Any]] = []
    files_scanned = 0
    truncated = False

    if env_text is not None:
        findings.extend(_scan_text_for_security_findings(env_text, source_label="env_text"))

    if workspace_path is not None:
        raw_root = Path(workspace_path)
        if not raw_root.exists() or not raw_root.is_dir():
            return (
                {
                    "error": f"workspace_path does not exist or is not a directory: '{workspace_path}'.",
                },
                True,
            )

        root = raw_root.resolve(strict=True)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current_dir = Path(dirpath)
            # Prune excluded directories and symlinks in-place
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIP_DIRS
                and not d.endswith(".egg-info")
                and not (current_dir / d).is_symlink()
            )

            for fname in sorted(filenames):
                file_path = current_dir / fname
                if file_path.is_symlink():
                    continue
                if not _is_scannable_config_file(file_path):
                    continue

                try:
                    resolved_file = file_path.resolve(strict=True)
                except OSError:
                    continue
                if not resolved_file.is_relative_to(root):
                    continue

                rel_label = resolved_file.relative_to(root).as_posix()

                if fname == "kb_id.txt":
                    findings.append(
                        {
                            "rule": "forbidden_kb_id_file",
                            "severity": "high",
                            "source": rel_label,
                            "line": None,
                            "detail": (
                                "Forbidden file 'kb_id.txt' exists in workspace. "
                                "Remove it and configure BEDROCK_KB_ID via environment variables."
                            ),
                        }
                    )

                if files_scanned >= MAX_WORKSPACE_FILES:
                    truncated = True
                    break

                try:
                    stat_info = resolved_file.stat()
                except OSError:
                    continue
                if stat_info.st_size > MAX_FILE_BYTES:
                    continue

                files_scanned += 1
                try:
                    content = resolved_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                if fname != "kb_id.txt":
                    findings.extend(
                        _scan_text_for_security_findings(content, source_label=rel_label)
                    )

            if truncated:
                break

    return (
        {
            "passed": len(findings) == 0,
            "finding_count": len(findings),
            "findings": findings,
            "scan_summary": {
                "env_text_scanned": env_text is not None,
                "workspace_scanned": workspace_path is not None,
                "files_scanned": files_scanned,
                "file_limit": MAX_WORKSPACE_FILES,
                "truncated": truncated,
            },
        },
        False,
    )


# ---------------------------------------------------------------------------
# Tool & Resource Registries
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_cookbook_recipes",
        "description": (
            "List the 10 Strands Bedrock Agents Cookbook use cases (uc01_web_scraping .. "
            "uc10_mcp_integration) and 1-Basic-agent scripts with required tools, env vars, "
            "and local preset support."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": (
                        "Optional recipe category filter (e.g. web, finance, enterprise, "
                        "rag, finops, data, ml, multi-agent, mcp, basic)."
                    ),
                },
                "offline_only": {
                    "type": "boolean",
                    "description": "When true, return only recipes that support offline execution.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_model_preset_config",
        "description": (
            "Generate validated Strands Agents SDK 1.x configuration, env vars, and Python "
            "snippet for mock, local Ollama, Apple Silicon MLX, or Amazon Bedrock presets. "
            "Enforces a strict loopback URL guard for local Ollama and MLX endpoints."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": list(MODEL_PRESETS.keys()),
                    "description": "Model preset identifier.",
                },
                "endpoint": {
                    "type": "string",
                    "description": (
                        "Optional endpoint URL override. Must be strict loopback "
                        "(localhost, 127.0.0.0/8, or ::1) for ollama and mlx presets."
                    ),
                },
                "model_id": {
                    "type": "string",
                    "description": "Optional model identifier override.",
                },
                "extended_thinking": {
                    "type": "boolean",
                    "description": "Enable Anthropic extended thinking on supported Bedrock Claude presets.",
                },
            },
            "required": ["preset"],
            "additionalProperties": False,
        },
    },
    {
        "name": "estimate_finops_cost",
        "description": (
            "Estimate Amazon Bedrock vs local preset ($0.00 API token billing) FinOps cost "
            "and projected monthly savings using published list-price assumptions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Input tokens per agent run.",
                },
                "output_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Output tokens per agent run.",
                },
                "bedrock_model_id": {
                    "type": "string",
                    "description": "Bedrock model ID or preset alias (default: Claude Sonnet 4).",
                },
                "local_preset": {
                    "type": "string",
                    "enum": LOCAL_PRESETS_LIST,
                    "description": "Local preset to compare against (default: ollama-qwen3).",
                },
                "monthly_runs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Projected monthly agent runs (default: 1000).",
                },
            },
            "required": ["input_tokens", "output_tokens"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_telemetry_config",
        "description": (
            "Generate Strands 1.x StrandsTelemetry setup code and env var checklist for "
            "console, OTLP, or Langfuse targets with placeholder keys only and loopback guard."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["console", "otlp", "langfuse"],
                    "description": "Telemetry exporter target.",
                },
                "service_name": {
                    "type": "string",
                    "description": "OpenTelemetry service name (default: strands-bedrock-agents-cookbook).",
                },
                "endpoint": {
                    "type": "string",
                    "description": "Optional OTLP collector or Langfuse host URL.",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_cookbook_env_security",
        "description": (
            "Read-only static security audit checking env text and/or bounded workspace config "
            "files for forbidden kb_id.txt files/reads, AWS access keys, private key headers, "
            "non-loopback OLLAMA_HOST/MLX_BASE_URL, and hardcoded Langfuse secrets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "env_text": {
                    "type": "string",
                    "description": "Raw .env or config text to audit.",
                },
                "workspace_path": {
                    "type": "string",
                    "description": (
                        "Optional directory path to audit small config files (bounded to 50 files, "
                        "no symlink traversal outside root)."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
]

TOOL_HANDLERS = {
    "list_cookbook_recipes": tool_list_cookbook_recipes,
    "get_model_preset_config": tool_get_model_preset_config,
    "estimate_finops_cost": tool_estimate_finops_cost,
    "generate_telemetry_config": tool_generate_telemetry_config,
    "check_cookbook_env_security": tool_check_cookbook_env_security,
}

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "cookbook://recipes/catalog",
        "name": "Cookbook Recipes Catalog",
        "description": "JSON catalog of all 10 Strands cookbook use cases and 1-Basic-agent scripts.",
        "mimeType": "application/json",
    },
    {
        "uri": "cookbook://pricing/assumptions",
        "name": "FinOps Pricing Assumptions",
        "description": (
            "Published AWS Bedrock on-demand list-price assumptions (USD per 1M tokens) vs "
            "local $0.00 API token cost and FinOps disclaimer."
        ),
        "mimeType": "application/json",
    },
]

RESOURCE_BUILDERS = {
    "cookbook://recipes/catalog": build_recipes_catalog,
    "cookbook://pricing/assumptions": build_pricing_assumptions,
}


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Dispatcher & Stdio Server Loop
# ---------------------------------------------------------------------------


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def handle_message(message: Any) -> dict[str, Any] | None:
    """Dispatch a single parsed JSON-RPC 2.0 message.

    Returns a response dict for requests, or None for notifications (which must
    not emit any stdout response per JSON-RPC 2.0 / MCP stdio specification).
    """
    if not isinstance(message, dict):
        return _jsonrpc_error(None, ERR_INVALID_REQUEST, "Invalid Request: expected JSON object.")

    is_notification = "id" not in message
    req_id = message.get("id")

    if message.get("jsonrpc") != "2.0":
        if is_notification:
            return _jsonrpc_error(None, ERR_INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'.")
        return _jsonrpc_error(req_id, ERR_INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'.")

    method = message.get("method")
    if not isinstance(method, str) or not method:
        return _jsonrpc_error(
            req_id if not is_notification else None,
            ERR_INVALID_REQUEST,
            "Invalid Request: 'method' must be a non-empty string.",
        )

    params = message.get("params")
    if params is not None and not isinstance(params, dict):
        if is_notification:
            return None
        return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "Invalid params: expected JSON object.")

    # Notifications (no id) never emit a response
    if method == "notifications/initialized" or (is_notification and method.startswith("notifications/")):
        return None
    if is_notification:
        return None

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {},
                    "resources": {},
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "Invalid params: missing tool call object.")
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in TOOL_HANDLERS:
            return _jsonrpc_error(
                req_id, ERR_INVALID_PARAMS, f"Invalid params: unknown tool '{tool_name}'."
            )
        raw_args = params.get("arguments", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return _jsonrpc_error(
                req_id, ERR_INVALID_PARAMS, "Invalid params: 'arguments' must be a JSON object."
            )

        handler = TOOL_HANDLERS[tool_name]
        try:
            payload, is_error = handler(raw_args)
        except Exception as exc:  # pragma: no cover - defensive fallback
            payload = {"error": f"Internal tool error: {exc}"}
            is_error = True

        return _jsonrpc_result(
            req_id,
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False),
                    }
                ],
                "isError": is_error,
            },
        )

    if method == "resources/list":
        return _jsonrpc_result(req_id, {"resources": RESOURCE_DEFINITIONS})

    if method == "resources/read":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "Invalid params: missing resource params.")
        uri = params.get("uri")
        if not isinstance(uri, str) or uri not in RESOURCE_BUILDERS:
            return _jsonrpc_error(
                req_id, ERR_INVALID_PARAMS, f"Invalid params: unknown resource URI '{uri}'."
            )
        resource_payload = RESOURCE_BUILDERS[uri]()
        return _jsonrpc_result(
            req_id,
            {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(resource_payload, ensure_ascii=False),
                    }
                ]
            },
        )

    return _jsonrpc_error(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: '{method}'.")


def process_line(line: str) -> dict[str, Any] | None:
    """Parse one newline-delimited JSON-RPC frame and return a response dict or None."""
    stripped = line.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return _jsonrpc_error(None, ERR_PARSE_ERROR, f"Parse error: {exc.msg}")
    return handle_message(parsed)


def serve_stdio(stdin: Any = None, stdout: Any = None) -> int:
    """Run the stdio MCP event loop until EOF."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for line in in_stream:
        response = process_line(line)
        if response is not None:
            encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
            out_stream.write(encoded + "\n")
            out_stream.flush()
    return 0


def main() -> int:
    """CLI entrypoint for `strands-cookbook-mcp` and `python3 mcp_server/cookbook_mcp_server.py`."""
    try:
        return serve_stdio()
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # pragma: no cover - fatal transport guard
        sys.stderr.write(f"[{SERVER_NAME}] fatal error: {exc}\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
