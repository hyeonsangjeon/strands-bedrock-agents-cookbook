"""FinOps token-cost estimation, CloudWatch usage query, and latency reporting utilities.

All per-1M-token USD rates in this module are explicitly tagged as
``published_list_price_assumption`` (never live AWS bills). All timing records are
explicitly tagged with ``execution_mode`` (``mock_offline``, ``live_ollama``,
``live_mlx``, ``live_bedrock``, or ``unexecuted``) so unexecuted projections are
never confused with measured runtime latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Sequence

from strands import tool

PRICING_BASIS_ASSUMPTION = "published_list_price_assumption"

VALID_EXECUTION_MODES: frozenset[str] = frozenset(
    {
        "mock_offline",
        "live_ollama",
        "live_mlx",
        "live_bedrock",
        "unexecuted",
    }
)

PRICING_DISCLAIMER = (
    "Amazon Bedrock token rates are published AWS Bedrock on-demand list-price "
    "assumptions ('published_list_price_assumption') for estimation only — never "
    "live AWS billing data — and are subject to regional, tier, prompt-caching, "
    "and pricing-date changes. Local Ollama and Apple Silicon MLX API token costs "
    "are $0.00 (API billing only; excludes user-owned hardware amortization, "
    "electricity, and operational overhead). Timing figures are strictly tagged "
    "with execution_mode and are never fabricated for unexecuted models."
)

LOCAL_COST_CAVEAT = (
    "Local inference incurs $0.00 in per-token API billing, but excludes user-owned "
    "hardware amortization, electricity, cooling, and operational maintenance. "
    "Actual throughput, latency, and quality depend on local hardware and model quantization."
)


@dataclass(frozen=True)
class ModelPricing:
    """Published list-price assumption for a single model identifier."""

    model_id: str
    display_name: str
    provider: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    pricing_basis: str = PRICING_BASIS_ASSUMPTION
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_PRICING_USD_PER_1M_TOKENS: dict[str, ModelPricing] = {
    "us.anthropic.claude-sonnet-4-20250514-v1:0": ModelPricing(
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        display_name="Claude Sonnet 4 (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": ModelPricing(
        model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        display_name="Claude 3.7 Sonnet (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": ModelPricing(
        model_id="us.anthropic.claude-3-5-haiku-20241022-v1:0",
        display_name="Claude 3.5 Haiku (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=0.80,
        output_usd_per_1m=4.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "us.amazon.nova-pro-v1:0": ModelPricing(
        model_id="us.amazon.nova-pro-v1:0",
        display_name="Amazon Nova Pro (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=0.80,
        output_usd_per_1m=3.20,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "us.amazon.nova-lite-v1:0": ModelPricing(
        model_id="us.amazon.nova-lite-v1:0",
        display_name="Amazon Nova Lite (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=0.06,
        output_usd_per_1m=0.24,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "us.amazon.nova-micro-v1:0": ModelPricing(
        model_id="us.amazon.nova-micro-v1:0",
        display_name="Amazon Nova Micro (Bedrock)",
        provider="bedrock",
        input_usd_per_1m=0.035,
        output_usd_per_1m=0.14,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="AWS Bedrock on-demand US cross-region inference list-price assumption.",
    ),
    "ollama/qwen3:8b": ModelPricing(
        model_id="ollama/qwen3:8b",
        display_name="Qwen3 8B (Local Ollama)",
        provider="ollama",
        input_usd_per_1m=0.00,
        output_usd_per_1m=0.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="$0.00 API token cost (excludes user-owned hardware amortization & electricity).",
    ),
    "ollama/llama3.2:latest": ModelPricing(
        model_id="ollama/llama3.2:latest",
        display_name="Llama 3.2 (Local Ollama)",
        provider="ollama",
        input_usd_per_1m=0.00,
        output_usd_per_1m=0.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="$0.00 API token cost (excludes user-owned hardware amortization & electricity).",
    ),
    "mlx/mlx-community/Qwen2.5-7B-Instruct-4bit": ModelPricing(
        model_id="mlx/mlx-community/Qwen2.5-7B-Instruct-4bit",
        display_name="Qwen2.5 7B 4-bit (Local MLX)",
        provider="mlx",
        input_usd_per_1m=0.00,
        output_usd_per_1m=0.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="$0.00 API token cost on Apple Silicon MLX (excludes hardware & electricity).",
    ),
    "mock/deterministic-cookbook-v1": ModelPricing(
        model_id="mock/deterministic-cookbook-v1",
        display_name="Deterministic Cookbook Mock (Offline)",
        provider="mock",
        input_usd_per_1m=0.00,
        output_usd_per_1m=0.00,
        pricing_basis=PRICING_BASIS_ASSUMPTION,
        notes="Offline deterministic test harness; $0.00 API cost and not live LLM inference.",
    ),
}

DEFAULT_COMPARISON_MODELS: tuple[str, ...] = (
    "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    "us.amazon.nova-pro-v1:0",
    "us.amazon.nova-lite-v1:0",
    "us.amazon.nova-micro-v1:0",
    "ollama/qwen3:8b",
    "mlx/mlx-community/Qwen2.5-7B-Instruct-4bit",
)


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_execution_mode(execution_mode: str) -> str:
    if execution_mode not in VALID_EXECUTION_MODES:
        allowed = ", ".join(sorted(VALID_EXECUTION_MODES))
        raise ValueError(
            f"Invalid execution_mode {execution_mode!r}. Expected one of: {allowed}"
        )
    return execution_mode


def get_model_pricing(model_id: str) -> ModelPricing:
    """Resolve pricing assumptions for a model ID, with $0.00 local/mock prefix fallback."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    normalized = model_id.strip()
    if normalized in MODEL_PRICING_USD_PER_1M_TOKENS:
        return MODEL_PRICING_USD_PER_1M_TOKENS[normalized]

    local_prefixes = (
        (
            "ollama/",
            "ollama",
            "Local Ollama",
            "$0.00 API token cost (excludes user-owned hardware amortization & electricity).",
        ),
        (
            "mlx/",
            "mlx",
            "Local MLX",
            "$0.00 API token cost on Apple Silicon MLX (excludes hardware & electricity).",
        ),
        (
            "mock/",
            "mock",
            "Offline Mock",
            "Offline mock harness; $0.00 API cost and not live LLM inference.",
        ),
    )
    for prefix, provider, label, notes in local_prefixes:
        if normalized.startswith(prefix) and len(normalized) > len(prefix):
            suffix = normalized[len(prefix) :]
            return ModelPricing(
                model_id=normalized,
                display_name=f"{suffix} ({label})",
                provider=provider,
                input_usd_per_1m=0.00,
                output_usd_per_1m=0.00,
                pricing_basis=PRICING_BASIS_ASSUMPTION,
                notes=notes,
            )

    known = ", ".join(sorted(MODEL_PRICING_USD_PER_1M_TOKENS))
    raise ValueError(
        f"Unknown model_id {model_id!r}. Known models: {known}. "
        "Custom local/mock models may use 'ollama/*', 'mlx/*', or 'mock/*' prefixes."
    )


@dataclass
class UsageRecord:
    """Observed or projected FinOps usage and latency record."""

    model_id: str
    provider: str
    execution_mode: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float | None
    cycle_count: int
    tool_calls: int
    estimated_api_cost_usd: float
    projected_1k_runs_usd: float
    pricing_basis: str
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_execution_mode(self.execution_mode)
        _validate_non_negative_int(self.input_tokens, "input_tokens")
        _validate_non_negative_int(self.output_tokens, "output_tokens")
        _validate_non_negative_int(self.total_tokens, "total_tokens")
        _validate_non_negative_int(self.cycle_count, "cycle_count")
        _validate_non_negative_int(self.tool_calls, "tool_calls")
        if self.latency_ms is not None:
            if isinstance(self.latency_ms, bool) or self.latency_ms < 0:
                raise ValueError(
                    f"latency_ms must be None or non-negative, got {self.latency_ms!r}"
                )
            if self.execution_mode == "unexecuted":
                raise ValueError(
                    "latency_ms must be None when execution_mode is 'unexecuted'"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_token_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    monthly_runs: int = 1000,
) -> dict[str, Any]:
    """Estimate per-run and projected monthly API token cost from published list-price assumptions."""
    _validate_non_negative_int(input_tokens, "input_tokens")
    _validate_non_negative_int(output_tokens, "output_tokens")
    if isinstance(monthly_runs, bool) or not isinstance(monthly_runs, int) or monthly_runs < 1:
        raise ValueError(f"monthly_runs must be an integer >= 1, got {monthly_runs!r}")

    pricing = get_model_pricing(model_id)
    raw_input_cost = (input_tokens / 1_000_000) * pricing.input_usd_per_1m
    raw_output_cost = (output_tokens / 1_000_000) * pricing.output_usd_per_1m
    raw_total_cost = raw_input_cost + raw_output_cost
    raw_monthly_cost = raw_total_cost * monthly_runs

    return {
        "model_id": pricing.model_id,
        "display_name": pricing.display_name,
        "provider": pricing.provider,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "monthly_runs": monthly_runs,
        "input_usd_per_1m": pricing.input_usd_per_1m,
        "output_usd_per_1m": pricing.output_usd_per_1m,
        "input_cost_usd": round(raw_input_cost, 10),
        "output_cost_usd": round(raw_output_cost, 10),
        "total_cost_usd": round(raw_total_cost, 10),
        "projected_monthly_cost_usd": round(raw_monthly_cost, 10),
        "pricing_basis": pricing.pricing_basis,
        "notes": pricing.notes,
        "disclaimer": PRICING_DISCLAIMER,
    }


@tool
def get_bedrock_token_count(
    model_id: str,
    start_time: datetime,
    end_time: datetime,
    granularity_seconds_period: int = 5,
    region: str = "us-west-2",
) -> str:
    """Calculate token counts for Amazon Bedrock model usage via CloudWatch metrics.

    Args:
        model_id: The Bedrock model ID.
        start_time: Start time for querying CloudWatch metrics.
        end_time: End time for querying CloudWatch metrics.
        granularity_seconds_period: Period in seconds for CloudWatch metrics.
        region: AWS region for the CloudWatch client.

    Returns:
        str: JSON containing token counts and invocation count.
    """
    import boto3

    resolved_start = (
        datetime.fromisoformat(start_time) if isinstance(start_time, str) else start_time
    )
    resolved_end = (
        datetime.fromisoformat(end_time) if isinstance(end_time, str) else end_time
    )

    cloudwatch = boto3.client("cloudwatch", region_name=region)

    namespace = "AWS/Bedrock"
    metrics = ["InputTokenCount", "OutputTokenCount", "Invocations"]
    results: dict[str, int] = {}

    dimension_value = (
        f"arn:aws:bedrock:{region}::foundation-model/{model_id}"
        if "titan" in model_id
        else model_id
    )

    for metric in metrics:
        response = cloudwatch.get_metric_statistics(
            Namespace=namespace,
            MetricName=metric,
            Dimensions=[
                {
                    "Name": "ModelId",
                    "Value": dimension_value,
                }
            ],
            StartTime=resolved_start,
            EndTime=resolved_end,
            Period=granularity_seconds_period,
            Statistics=["Sum"],
        )
        total_tokens = sum(dp["Sum"] for dp in response.get("Datapoints", []))
        results[metric] = int(total_tokens)

    json_token = {
        "model_id": model_id,
        "region": region,
        "start_time": resolved_start.isoformat(),
        "end_time": resolved_end.isoformat(),
        "duration in minutes": (resolved_end - resolved_start).total_seconds() / 60,
        "input_tokens": results.get("InputTokenCount", 0),
        "output_tokens": results.get("OutputTokenCount", 0),
        "invocation_count": results.get("Invocations", 0),
    }

    return json.dumps(json_token)


@tool
def estimate_llm_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    monthly_runs: int = 1000,
) -> str:
    """Estimate per-run and monthly LLM API token cost using published list-price assumptions.

    Args:
        model_id: Model ID (e.g. 'us.anthropic.claude-sonnet-4-20250514-v1:0' or 'ollama/qwen3:8b').
        input_tokens: Non-negative number of input tokens per run.
        output_tokens: Non-negative number of output tokens per run.
        monthly_runs: Projected monthly invocation count (>= 1).

    Returns:
        str: JSON cost estimate including pricing_basis and disclaimer.
    """
    estimate = estimate_token_cost(
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        monthly_runs=monthly_runs,
    )
    return json.dumps(estimate, indent=2)


@tool
def compare_bedrock_vs_local_cost(
    input_tokens: int,
    output_tokens: int,
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0",
    local_model_id: str = "ollama/qwen3:8b",
    monthly_runs: int = 1000,
) -> str:
    """Compare estimated API token cost of an Amazon Bedrock model against a local model.

    Args:
        input_tokens: Non-negative number of input tokens per run.
        output_tokens: Non-negative number of output tokens per run.
        bedrock_model_id: Amazon Bedrock model ID to estimate.
        local_model_id: Local Ollama/MLX model ID (default 'ollama/qwen3:8b').
        monthly_runs: Projected monthly invocation count (>= 1).

    Returns:
        str: JSON comparison with per-run savings, projected monthly savings, and caveats.
    """
    bedrock_est = estimate_token_cost(
        model_id=bedrock_model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        monthly_runs=monthly_runs,
    )
    local_est = estimate_token_cost(
        model_id=local_model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        monthly_runs=monthly_runs,
    )

    savings_per_run_usd = round(
        bedrock_est["total_cost_usd"] - local_est["total_cost_usd"], 10
    )
    projected_monthly_savings_usd = round(
        bedrock_est["projected_monthly_cost_usd"]
        - local_est["projected_monthly_cost_usd"],
        10,
    )

    payload = {
        "bedrock": bedrock_est,
        "local": local_est,
        "monthly_runs": monthly_runs,
        "savings_per_run_usd": savings_per_run_usd,
        "projected_monthly_savings_usd": projected_monthly_savings_usd,
        "pricing_basis": PRICING_BASIS_ASSUMPTION,
        "local_caveat": LOCAL_COST_CAVEAT,
        "disclaimer": PRICING_DISCLAIMER,
    }
    return json.dumps(payload, indent=2)


def extract_usage_from_agent_result(
    result: Any,
    *,
    model_id: str,
    provider: str,
    execution_mode: str,
    measured_wall_ms: float | None = None,
    notes: str = "",
) -> UsageRecord:
    """Extract token usage, latency, cycle count, and tool calls from a Strands AgentResult."""
    _validate_execution_mode(execution_mode)

    metrics = getattr(result, "metrics", None)
    accumulated_usage = getattr(metrics, "accumulated_usage", None) or {}
    accumulated_metrics = getattr(metrics, "accumulated_metrics", None) or {}
    cycle_durations = getattr(metrics, "cycle_durations", None) or []

    input_tokens = int(accumulated_usage.get("inputTokens", 0) or 0)
    output_tokens = int(accumulated_usage.get("outputTokens", 0) or 0)
    raw_total = accumulated_usage.get("totalTokens")
    total_tokens = (
        int(raw_total) if raw_total is not None else (input_tokens + output_tokens)
    )

    sdk_latency_ms = accumulated_metrics.get("latencyMs")
    latency_ms: float | None
    if execution_mode == "unexecuted":
        latency_ms = None
    elif measured_wall_ms is not None:
        latency_ms = round(float(measured_wall_ms), 3)
    elif sdk_latency_ms is not None and float(sdk_latency_ms) > 0:
        latency_ms = round(float(sdk_latency_ms), 3)
    elif cycle_durations:
        latency_ms = round(sum(float(d) for d in cycle_durations) * 1000.0, 3)
    elif sdk_latency_ms is not None:
        latency_ms = round(float(sdk_latency_ms), 3)
    else:
        latency_ms = None

    cycle_count = int(getattr(metrics, "cycle_count", 0) or 0)
    tool_metrics = getattr(metrics, "tool_metrics", None) or {}
    tool_calls = sum(int(getattr(m, "call_count", 0) or 0) for m in tool_metrics.values())

    cost_est = estimate_token_cost(
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        monthly_runs=1000,
    )

    resolved_notes = notes
    if execution_mode == "mock_offline" and not resolved_notes:
        resolved_notes = (
            "Harness/pipeline overhead only (mock_offline); not live LLM inference."
        )

    return UsageRecord(
        model_id=cost_est["model_id"],
        provider=provider,
        execution_mode=execution_mode,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        cycle_count=cycle_count,
        tool_calls=tool_calls,
        estimated_api_cost_usd=cost_est["total_cost_usd"],
        projected_1k_runs_usd=cost_est["projected_monthly_cost_usd"],
        pricing_basis=cost_est["pricing_basis"],
        notes=resolved_notes,
    )


def _format_usd(value: float) -> str:
    if value == 0:
        return "$0.00"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}" if value < 1.0 else f"${value:,.2f}"


def _format_latency(record: UsageRecord) -> str:
    if record.execution_mode == "unexecuted" or record.latency_ms is None:
        return "Not measured (run locally)"
    if record.execution_mode == "mock_offline":
        return f"{record.latency_ms:.2f} ms (harness/pipeline overhead — mock_offline)"
    return f"{record.latency_ms:.2f} ms"


class CostLatencyReporter:
    """Collects FinOps cost projections and measured run timings with strict provenance labels."""

    def __init__(self, *, monthly_runs: int = 1000) -> None:
        if isinstance(monthly_runs, bool) or not isinstance(monthly_runs, int) or monthly_runs < 1:
            raise ValueError(f"monthly_runs must be an integer >= 1, got {monthly_runs!r}")
        self.monthly_runs = monthly_runs
        self.records: list[UsageRecord] = []

    def add_record(self, record: UsageRecord) -> UsageRecord:
        self.records.append(record)
        return record

    def add_from_agent_result(
        self,
        result: Any,
        *,
        model_id: str,
        provider: str,
        execution_mode: str,
        measured_wall_ms: float | None = None,
        notes: str = "",
    ) -> UsageRecord:
        record = extract_usage_from_agent_result(
            result,
            model_id=model_id,
            provider=provider,
            execution_mode=execution_mode,
            measured_wall_ms=measured_wall_ms,
            notes=notes,
        )
        return self.add_record(record)

    def add_pricing_scenario(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        *,
        latency_ms: float | None = None,
        execution_mode: str = "unexecuted",
        notes: str = "",
    ) -> UsageRecord:
        _validate_execution_mode(execution_mode)
        if execution_mode == "unexecuted" and latency_ms is not None:
            raise ValueError(
                "latency_ms must be None when execution_mode is 'unexecuted'"
            )
        est_1k = estimate_token_cost(
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            monthly_runs=1000,
        )
        record = UsageRecord(
            model_id=est_1k["model_id"],
            provider=est_1k["provider"],
            execution_mode=execution_mode,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_ms=latency_ms,
            cycle_count=0,
            tool_calls=0,
            estimated_api_cost_usd=est_1k["total_cost_usd"],
            projected_1k_runs_usd=est_1k["projected_monthly_cost_usd"],
            pricing_basis=est_1k["pricing_basis"],
            notes=notes or est_1k["notes"],
        )
        return self.add_record(record)

    def _referenced_pricing_assumptions(self) -> list[dict[str, Any]]:
        seen: dict[str, ModelPricing] = {}
        for record in self.records:
            if record.model_id not in seen:
                seen[record.model_id] = get_model_pricing(record.model_id)
        if not seen:
            for model_id, pricing in MODEL_PRICING_USD_PER_1M_TOKENS.items():
                seen[model_id] = pricing
        return [pricing.to_dict() for pricing in seen.values()]

    def to_dict(self) -> dict[str, Any]:
        measured_records = [
            record.to_dict()
            for record in self.records
            if record.execution_mode != "unexecuted"
        ]
        unexecuted_scenarios = [
            {
                **record.to_dict(),
                "projected_monthly_runs": self.monthly_runs,
                "projected_monthly_cost_usd": round(
                    record.estimated_api_cost_usd * self.monthly_runs, 10
                ),
            }
            for record in self.records
            if record.execution_mode == "unexecuted"
        ]
        return {
            "pricing_basis": PRICING_BASIS_ASSUMPTION,
            "monthly_runs": self.monthly_runs,
            "pricing_assumptions": self._referenced_pricing_assumptions(),
            "measured_records": measured_records,
            "unexecuted_scenarios": unexecuted_scenarios,
            "disclaimer": PRICING_DISCLAIMER,
        }

    def to_markdown(self) -> str:
        data = self.to_dict()
        lines: list[str] = [
            "# FinOps Cost & Latency Report",
            "",
            "## Pricing Assumptions (`published_list_price_assumption`)",
            "",
            "| Model ID | Provider | Input ($/1M) | Output ($/1M) | Pricing Basis | Notes |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
        for item in data["pricing_assumptions"]:
            lines.append(
                f"| `{item['model_id']}` | {item['provider']} | "
                f"${item['input_usd_per_1m']:.3f} | ${item['output_usd_per_1m']:.3f} | "
                f"`{item['pricing_basis']}` | {item['notes']} |"
            )

        lines.extend(
            [
                "",
                "## Measured Timings (Observed Runs)",
                "",
            ]
        )
        measured = [r for r in self.records if r.execution_mode != "unexecuted"]
        if not measured:
            lines.append(
                "_No runs executed yet — run a local/live preset to record measured timings._"
            )
        else:
            lines.extend(
                [
                    "| Model ID | Execution Mode | Tokens (In / Out / Total) | Measured Latency | Cycles | Tool Calls | Est. API Cost / Run | Projected 1k Runs | Notes |",
                    "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for record in measured:
                notes_text = record.notes
                if (
                    record.execution_mode == "mock_offline"
                    and "harness" not in notes_text.lower()
                ):
                    notes_text = (
                        f"Harness/pipeline overhead only (not live LLM inference). {notes_text}"
                    ).strip()
                lines.append(
                    f"| `{record.model_id}` | `{record.execution_mode}` | "
                    f"{record.input_tokens:,} / {record.output_tokens:,} / {record.total_tokens:,} | "
                    f"{_format_latency(record)} | {record.cycle_count} | {record.tool_calls} | "
                    f"{_format_usd(record.estimated_api_cost_usd)} | "
                    f"{_format_usd(record.projected_1k_runs_usd)} | {notes_text} |"
                )

        unexecuted = [r for r in self.records if r.execution_mode == "unexecuted"]
        lines.extend(
            [
                "",
                "## Unexecuted Cost Projections (Assumptions Only)",
                "",
            ]
        )
        if not unexecuted:
            lines.append("_No unexecuted pricing scenarios added._")
        else:
            monthly_col = f"Projected {self.monthly_runs:,} Runs"
            lines.extend(
                [
                    f"| Model ID | Execution Mode | Tokens (In / Out / Total) | Latency | Est. API Cost / Run | {monthly_col} | Pricing Basis |",
                    "| --- | --- | ---: | --- | ---: | ---: | --- |",
                ]
            )
            for record in unexecuted:
                projected_monthly = round(
                    record.estimated_api_cost_usd * self.monthly_runs, 10
                )
                lines.append(
                    f"| `{record.model_id}` | `{record.execution_mode}` | "
                    f"{record.input_tokens:,} / {record.output_tokens:,} / {record.total_tokens:,} | "
                    f"{_format_latency(record)} | "
                    f"{_format_usd(record.estimated_api_cost_usd)} | "
                    f"{_format_usd(projected_monthly)} | `{record.pricing_basis}` |"
                )

        lines.extend(
            [
                "",
                f"> **Disclaimer**: {PRICING_DISCLAIMER}",
            ]
        )
        return "\n".join(lines)


def _parse_models_arg(raw_models: Sequence[str] | None) -> list[str]:
    if not raw_models:
        return list(DEFAULT_COMPARISON_MODELS)
    parsed: list[str] = []
    for entry in raw_models:
        for item in entry.split(","):
            cleaned = item.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed or list(DEFAULT_COMPARISON_MODELS)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `strands-cookbook-finops`."""
    parser = argparse.ArgumentParser(
        prog="strands-cookbook-finops",
        description=(
            "Compare Amazon Bedrock vs local Ollama/MLX token-cost estimates using "
            "published list-price assumptions (never live AWS bills or fabricated timings)."
        ),
    )
    parser.add_argument(
        "--input-tokens",
        type=int,
        default=2000,
        help="Input tokens per agent run (default: 2000).",
    )
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=500,
        help="Output tokens per agent run (default: 500).",
    )
    parser.add_argument(
        "--monthly-runs",
        type=int,
        default=1000,
        help="Projected monthly runs (default: 1000).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs to compare (space- or comma-separated).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        dest="output_format",
        help="Output format (default: markdown).",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    models = _parse_models_arg(args.models)

    try:
        reporter = CostLatencyReporter(monthly_runs=args.monthly_runs)
        for model_id in models:
            reporter.add_pricing_scenario(
                model_id=model_id,
                input_tokens=args.input_tokens,
                output_tokens=args.output_tokens,
                execution_mode="unexecuted",
            )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.output_format == "json":
        print(json.dumps(reporter.to_dict(), indent=2))
    else:
        print(reporter.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


