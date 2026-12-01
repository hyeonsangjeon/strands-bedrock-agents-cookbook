"""Tests for FinOps cost/latency reporting (`llm_cost_utils.py`) and observability (`cookbook/observability.py`)."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from strands import Agent
from strands.telemetry import StrandsTelemetry

from cookbook.observability import (
    TelemetryConfig,
    build_langfuse_otlp_endpoint,
    build_langfuse_otlp_headers,
    configure_strands_telemetry,
    redact_headers,
    summarize_spans,
)
from llm_cost_utils import (
    MODEL_PRICING_USD_PER_1M_TOKENS,
    PRICING_BASIS_ASSUMPTION,
    PRICING_DISCLAIMER,
    CostLatencyReporter,
    UsageRecord,
    compare_bedrock_vs_local_cost,
    estimate_llm_cost,
    estimate_token_cost,
    extract_usage_from_agent_result,
    get_bedrock_token_count,
    get_model_pricing,
)
from llm_cost_utils import (
    main as finops_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# llm_cost_utils: import cleanliness & pricing math
# ---------------------------------------------------------------------------


def test_llm_cost_utils_has_no_top_level_aws_or_analytics_imports() -> None:
    source = (REPO_ROOT / "llm_cost_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_top_level = {"boto3", "botocore", "pandas", "retrying", "pprint"}
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])
    assert top_level_imports.isdisjoint(forbidden_top_level)


@pytest.mark.parametrize(
    ("model_id", "input_tokens", "output_tokens", "expected_input", "expected_output"),
    [
        (
            "us.anthropic.claude-sonnet-4-20250514-v1:0",
            2_000,
            500,
            0.006,
            0.0075,
        ),
        (
            "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
            1_000_000,
            1_000_000,
            3.0,
            15.0,
        ),
        (
            "us.anthropic.claude-3-5-haiku-20241022-v1:0",
            1_000_000,
            1_000_000,
            0.80,
            4.00,
        ),
        (
            "us.amazon.nova-pro-v1:0",
            1_000_000,
            1_000_000,
            0.80,
            3.20,
        ),
        (
            "us.amazon.nova-lite-v1:0",
            1_000_000,
            1_000_000,
            0.06,
            0.24,
        ),
        (
            "us.amazon.nova-micro-v1:0",
            1_000_000,
            1_000_000,
            0.035,
            0.14,
        ),
        ("ollama/qwen3:8b", 100_000, 50_000, 0.0, 0.0),
        ("ollama/llama3.2:latest", 50_000, 25_000, 0.0, 0.0),
        ("mlx/mlx-community/Qwen2.5-7B-Instruct-4bit", 100_000, 50_000, 0.0, 0.0),
        ("mock/deterministic-cookbook-v1", 10_000, 5_000, 0.0, 0.0),
        ("ollama/custom-local-model:7b", 500_000, 100_000, 0.0, 0.0),
        ("mlx/mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit", 500_000, 100_000, 0.0, 0.0),
        ("mock/unit-test-model", 1_000, 1_000, 0.0, 0.0),
    ],
)
def test_estimate_token_cost_exact_math(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    expected_input: float,
    expected_output: float,
) -> None:
    est = estimate_token_cost(
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        monthly_runs=1_000,
    )
    expected_total = round(expected_input + expected_output, 10)
    assert est["input_cost_usd"] == pytest.approx(expected_input)
    assert est["output_cost_usd"] == pytest.approx(expected_output)
    assert est["total_cost_usd"] == pytest.approx(expected_total)
    assert est["projected_monthly_cost_usd"] == pytest.approx(round(expected_total * 1_000, 10))
    assert est["pricing_basis"] == PRICING_BASIS_ASSUMPTION
    assert est["disclaimer"] == PRICING_DISCLAIMER


def test_estimate_token_cost_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="input_tokens"):
        estimate_token_cost("us.anthropic.claude-sonnet-4-20250514-v1:0", -1, 100)
    with pytest.raises(ValueError, match="output_tokens"):
        estimate_token_cost("us.anthropic.claude-sonnet-4-20250514-v1:0", 100, -5)
    with pytest.raises(ValueError, match="monthly_runs"):
        estimate_token_cost("us.anthropic.claude-sonnet-4-20250514-v1:0", 100, 100, monthly_runs=0)
    with pytest.raises(ValueError, match="Unknown model_id"):
        get_model_pricing("unknown-cloud/does-not-exist")


def test_all_catalog_models_tagged_as_published_list_price_assumption() -> None:
    assert len(MODEL_PRICING_USD_PER_1M_TOKENS) >= 10
    for pricing in MODEL_PRICING_USD_PER_1M_TOKENS.values():
        assert pricing.pricing_basis == "published_list_price_assumption"


# ---------------------------------------------------------------------------
# llm_cost_utils: @tool functions & mocked CloudWatch call
# ---------------------------------------------------------------------------


def test_tool_estimate_llm_cost_and_compare_bedrock_vs_local() -> None:
    est_raw = estimate_llm_cost(
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        input_tokens=2_000,
        output_tokens=500,
        monthly_runs=1_000,
    )
    est = json.loads(est_raw)
    assert est["total_cost_usd"] == pytest.approx(0.0135)
    assert est["projected_monthly_cost_usd"] == pytest.approx(13.5)
    assert est["pricing_basis"] == "published_list_price_assumption"

    cmp_raw = compare_bedrock_vs_local_cost(
        input_tokens=2_000,
        output_tokens=500,
        bedrock_model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        local_model_id="ollama/qwen3:8b",
        monthly_runs=1_000,
    )
    cmp_data = json.loads(cmp_raw)
    assert cmp_data["savings_per_run_usd"] == pytest.approx(0.0135)
    assert cmp_data["projected_monthly_savings_usd"] == pytest.approx(13.5)
    assert cmp_data["pricing_basis"] == "published_list_price_assumption"
    assert "hardware" in cmp_data["local_caveat"].lower()
    assert cmp_data["local"]["total_cost_usd"] == 0.0


def test_get_bedrock_token_count_mocked_cloudwatch_and_region() -> None:
    mock_cw = MagicMock()
    mock_cw.get_metric_statistics.side_effect = [
        {"Datapoints": [{"Sum": 1200.0}, {"Sum": 300.0}]},  # InputTokenCount
        {"Datapoints": [{"Sum": 450.0}]},  # OutputTokenCount
        {"Datapoints": [{"Sum": 3.0}]},  # Invocations
    ]

    start = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, 10, 30, tzinfo=timezone.utc)

    with patch("boto3.client", return_value=mock_cw) as mock_client:
        raw = get_bedrock_token_count(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            start_time=start,
            end_time=end,
            granularity_seconds_period=60,
            region="us-east-1",
        )

    mock_client.assert_called_once_with("cloudwatch", region_name="us-east-1")
    payload = json.loads(raw)
    assert payload["model_id"] == "us.anthropic.claude-sonnet-4-20250514-v1:0"
    assert payload["input_tokens"] == 1500
    assert payload["output_tokens"] == 450
    assert payload["invocation_count"] == 3
    assert payload["duration in minutes"] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# CostLatencyReporter & extract_usage_from_agent_result & CLI
# ---------------------------------------------------------------------------


def test_extract_usage_from_agent_result_and_reporter_separation() -> None:
    fake_result = SimpleNamespace(
        metrics=SimpleNamespace(
            accumulated_usage={"inputTokens": 400, "outputTokens": 120, "totalTokens": 520},
            accumulated_metrics={"latencyMs": 14.5},
            cycle_count=2,
            cycle_durations=[0.01, 0.005],
            tool_metrics={
                "estimate_llm_cost": SimpleNamespace(call_count=1),
                "compare_bedrock_vs_local_cost": SimpleNamespace(call_count=2),
            },
        )
    )

    record = extract_usage_from_agent_result(
        fake_result,
        model_id="mock/deterministic-cookbook-v1",
        provider="mock",
        execution_mode="mock_offline",
        measured_wall_ms=18.25,
    )
    assert isinstance(record, UsageRecord)
    assert record.execution_mode == "mock_offline"
    assert record.input_tokens == 400
    assert record.output_tokens == 120
    assert record.total_tokens == 520
    assert record.latency_ms == pytest.approx(18.25)
    assert record.cycle_count == 2
    assert record.tool_calls == 3
    assert record.estimated_api_cost_usd == 0.0
    assert record.pricing_basis == "published_list_price_assumption"

    reporter = CostLatencyReporter(monthly_runs=1_000)
    reporter.add_record(record)
    reporter.add_pricing_scenario(
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        input_tokens=2_000,
        output_tokens=500,
        execution_mode="unexecuted",
    )
    reporter.add_pricing_scenario(
        "ollama/qwen3:8b",
        input_tokens=2_000,
        output_tokens=500,
        execution_mode="unexecuted",
    )

    with pytest.raises(ValueError, match="latency_ms must be None"):
        reporter.add_pricing_scenario(
            "us.amazon.nova-lite-v1:0",
            input_tokens=100,
            output_tokens=50,
            latency_ms=42.0,
            execution_mode="unexecuted",
        )

    data = reporter.to_dict()
    assert len(data["measured_records"]) == 1
    assert data["measured_records"][0]["execution_mode"] == "mock_offline"
    assert len(data["unexecuted_scenarios"]) == 2
    assert all(s["execution_mode"] == "unexecuted" for s in data["unexecuted_scenarios"])
    assert all(s["latency_ms"] is None for s in data["unexecuted_scenarios"])
    assert len(data["pricing_assumptions"]) == 3
    assert data["disclaimer"] == PRICING_DISCLAIMER

    md = reporter.to_markdown()
    assert "## Pricing Assumptions" in md
    assert "## Measured Timings" in md
    assert "## Unexecuted Cost Projections" in md
    assert "Not measured (run locally)" in md
    assert "harness/pipeline overhead" in md
    assert "`mock_offline`" in md
    assert "`unexecuted`" in md
    assert "`published_list_price_assumption`" in md


def test_finops_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = finops_main(["--input-tokens", "2000", "--output-tokens", "500", "--format", "json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["pricing_basis"] == "published_list_price_assumption"
    assert payload["measured_records"] == []
    assert len(payload["unexecuted_scenarios"]) >= 5
    claude = next(
        s
        for s in payload["unexecuted_scenarios"]
        if s["model_id"] == "us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    assert claude["estimated_api_cost_usd"] == pytest.approx(0.0135)
    assert claude["projected_monthly_cost_usd"] == pytest.approx(13.5)
    assert claude["latency_ms"] is None


# ---------------------------------------------------------------------------
# cookbook/observability.py: StrandsTelemetry, Langfuse helpers, redaction
# ---------------------------------------------------------------------------


def test_build_langfuse_endpoint_and_rfc7617_basic_auth_headers() -> None:
    assert build_langfuse_otlp_endpoint() == "https://cloud.langfuse.com/api/public/otel"
    assert (
        build_langfuse_otlp_endpoint("https://us.cloud.langfuse.com/")
        == "https://us.cloud.langfuse.com/api/public/otel"
    )
    assert (
        build_langfuse_otlp_endpoint("https://langfuse.internal/api/public/otel/")
        == "https://langfuse.internal/api/public/otel"
    )
    assert (
        build_langfuse_otlp_endpoint("http://127.0.0.1:3000/api/public/otel/v1/traces")
        == "http://127.0.0.1:3000/api/public/otel"
    )
    with pytest.raises(ValueError):
        build_langfuse_otlp_endpoint("not-a-valid-host")

    pk = "pk-lf-test-public-123"
    sk = "sk-lf-super-secret-999"
    headers = build_langfuse_otlp_headers(pk, sk)
    expected_b64 = base64.b64encode(f"{pk}:{sk}".encode("utf-8")).decode("ascii")
    assert headers == {"Authorization": f"Basic {expected_b64}"}

    with pytest.raises(ValueError):
        build_langfuse_otlp_headers("", sk)
    with pytest.raises(ValueError):
        build_langfuse_otlp_headers(pk, "   ")


def test_redact_headers_and_summarize_spans_never_leak_secrets() -> None:
    pk = "pk-lf-unit-test"
    sk = "sk-lf-NEVER-EXPOSE-ME-987654"
    raw_headers = {
        **build_langfuse_otlp_headers(pk, sk),
        "X-Api-Key": "top-secret-key",
        "X-Custom-Env": "local-dev",
    }
    redacted = redact_headers(raw_headers)
    serialized_redacted = json.dumps(redacted)
    assert redacted["Authorization"] == "Basic ***REDACTED***"
    assert redacted["X-Api-Key"] == "***REDACTED***"
    assert redacted["X-Custom-Env"] == "local-dev"
    assert sk not in serialized_redacted
    assert raw_headers["Authorization"] not in serialized_redacted

    # Verify dry_run Langfuse config never leaks secret key or raw Basic token.
    telemetry, config, exporter = configure_strands_telemetry(
        mode="langfuse",
        langfuse_public_key=pk,
        langfuse_secret_key=sk,
        langfuse_host="https://cloud.langfuse.com",
        dry_run=True,
    )
    assert isinstance(telemetry, StrandsTelemetry)
    assert isinstance(config, TelemetryConfig)
    assert exporter is None
    assert config.dry_run is True
    assert config.headers_configured is True
    assert config.otlp_endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    config_json = json.dumps(config.to_dict())
    assert sk not in config_json
    assert raw_headers["Authorization"] not in config_json
    assert config.redacted_headers == {"Authorization": "Basic ***REDACTED***"}

    # Verify summarize_spans strips secret/token/authorization/password/key attributes
    # AND redacts inline Authorization / sk-lf- values.
    provider = SDKTracerProvider()
    _, _, mem_exporter = configure_strands_telemetry(mode="memory", tracer_provider=provider)
    tracer = provider.get_tracer("test-sanitization")
    with tracer.start_as_current_span("sanitization-check") as span:
        span.set_attribute("gen_ai.system", "strands-agents")
        span.set_attribute("langfuse_secret_key", sk)
        span.set_attribute("http.authorization", raw_headers["Authorization"])
        span.set_attribute("auth_token", "tok-abc-123")
        span.set_attribute("db.password", "hunter2")
        span.set_attribute("api.key", "k-12345")
        span.set_attribute("unclassified.header", raw_headers["Authorization"])
        span.set_attribute("unclassified.note", f"leaked {sk}")

    summaries = summarize_spans(mem_exporter.get_finished_spans())
    assert len(summaries) == 1
    attrs = summaries[0]["attributes"]
    summary_json = json.dumps(summaries)
    assert attrs["gen_ai.system"] == "strands-agents"
    for forbidden_key in (
        "langfuse_secret_key",
        "http.authorization",
        "auth_token",
        "db.password",
        "api.key",
    ):
        assert forbidden_key not in attrs
    assert sk not in summary_json
    assert raw_headers["Authorization"] not in summary_json
    assert "hunter2" not in summary_json
    assert "tok-abc-123" not in summary_json


def test_configure_strands_telemetry_memory_captures_real_strands_agent_spans() -> None:
    telemetry, config, exporter = configure_strands_telemetry(
        mode="memory",
        service_name="test-finops-agent",
    )
    assert isinstance(telemetry, StrandsTelemetry)
    assert config.mode == "memory"
    assert config.service_name == "test-finops-agent"
    assert exporter is not None

    # Load standalone offline demo model from example script to exercise full Agent loop.
    example_path = REPO_ROOT / "examples" / "telemetry_export_example.py"
    spec = importlib.util.spec_from_file_location("telemetry_export_example", example_path)
    assert spec is not None and spec.loader is not None
    example_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example_mod)

    agent = Agent(
        model=example_mod._OfflineTelemetryDemoModel(),
        tools=[compare_bedrock_vs_local_cost],
        callback_handler=None,
    )
    result = agent("Compare Bedrock vs local cost.")
    assert "Offline demo complete" in str(result)

    raw_spans = exporter.get_finished_spans()
    summaries = summarize_spans(raw_spans)
    span_names = [s["name"] for s in summaries]
    assert len(summaries) >= 3
    assert any("invoke_agent" in name for name in span_names)
    assert any("chat" in name for name in span_names)
    assert any("compare_bedrock_vs_local_cost" in name for name in span_names)
    assert all(s["duration_ms"] is not None and s["duration_ms"] >= 0 for s in summaries)


def test_configure_strands_telemetry_otlp_and_langfuse_wire_exporter_without_network() -> None:
    with patch.object(
        StrandsTelemetry, "setup_otlp_exporter", return_value=None
    ) as mock_setup:
        _, otlp_cfg, _ = configure_strands_telemetry(
            mode="otlp",
            otlp_endpoint="http://127.0.0.1:4318",
        )
        assert otlp_cfg.otlp_endpoint == "http://127.0.0.1:4318/v1/traces"
        mock_setup.assert_called_once_with(endpoint="http://127.0.0.1:4318/v1/traces")

    with patch.object(
        StrandsTelemetry, "setup_otlp_exporter", return_value=None
    ) as mock_setup:
        _, lf_cfg, _ = configure_strands_telemetry(
            mode="langfuse",
            langfuse_public_key="pk-lf-1",
            langfuse_secret_key="sk-lf-2",
            langfuse_host="https://cloud.langfuse.com",
        )
        expected_headers = build_langfuse_otlp_headers("pk-lf-1", "sk-lf-2")
        assert lf_cfg.otlp_endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
        assert lf_cfg.redacted_headers == {"Authorization": "Basic ***REDACTED***"}
        mock_setup.assert_called_once_with(
            endpoint="https://cloud.langfuse.com/api/public/otel/v1/traces",
            headers=expected_headers,
        )


# ---------------------------------------------------------------------------
# End-to-end CLI smoke tests for examples/telemetry_export_example.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["memory", "langfuse-dryrun"])
def test_telemetry_export_example_cli_exits_zero(mode: str) -> None:
    script = REPO_ROOT / "examples" / "telemetry_export_example.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--mode", mode],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "Captured OpenTelemetry Spans" in proc.stdout
    assert "published_list_price_assumption" in proc.stdout
    assert "Not measured (run locally)" in proc.stdout
    if mode == "langfuse-dryrun":
        assert "Basic ***REDACTED***" in proc.stdout
        assert "sk-lf-dryrun-example" not in proc.stdout
