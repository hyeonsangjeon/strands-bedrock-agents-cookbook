"""Runnable OpenTelemetry + Langfuse + FinOps example for Strands Agents.

Usage:
    uv run --python 3.12 python examples/telemetry_export_example.py --mode memory
    uv run --python 3.12 python examples/telemetry_export_example.py --mode console
    uv run --python 3.12 python examples/telemetry_export_example.py --mode langfuse-dryrun
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator, AsyncIterable, Sequence, Type, TypeVar

from pydantic import BaseModel
from strands import Agent
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

# Ensure repo root is importable when executed directly as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cookbook.observability import configure_strands_telemetry, summarize_spans  # noqa: E402
from llm_cost_utils import (  # noqa: E402
    CostLatencyReporter,
    compare_bedrock_vs_local_cost,
    estimate_llm_cost,
)

T = TypeVar("T", bound=BaseModel)


class _OfflineTelemetryDemoModel(Model):
    """Minimal deterministic offline Strands Model used if cookbook.presets is unavailable."""

    def __init__(self, model_id: str = "mock/deterministic-cookbook-v1") -> None:
        self._config: dict[str, Any] = {"model_id": model_id}

    def update_config(self, **model_config: Any) -> None:
        self._config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        has_tool_result = any(
            isinstance(block, dict) and "toolResult" in block
            for msg in messages
            for block in msg.get("content", [])
        )
        available_tools = {spec["name"] for spec in (tool_specs or [])}

        if not has_tool_result and "compare_bedrock_vs_local_cost" in available_tools:
            tool_input = json.dumps(
                {
                    "input_tokens": 2000,
                    "output_tokens": 500,
                    "bedrock_model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
                    "local_model_id": "ollama/qwen3:8b",
                    "monthly_runs": 1000,
                }
            )
            yield {"messageStart": {"role": "assistant"}}
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": "tooluse-finops-demo-1",
                            "name": "compare_bedrock_vs_local_cost",
                        }
                    }
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": tool_input}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            yield {
                "metadata": {
                    "usage": {"inputTokens": 120, "outputTokens": 45, "totalTokens": 165},
                    "metrics": {"latencyMs": 1},
                }
            }
            return

        reply = (
            "Offline demo complete: compared Claude Sonnet 4 (Bedrock published list-price "
            "assumption) vs local Ollama qwen3:8b ($0.00 API token cost, excluding hardware/power)."
        )
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": reply}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {
            "metadata": {
                "usage": {"inputTokens": 210, "outputTokens": 38, "totalTokens": 248},
                "metrics": {"latencyMs": 1},
            }
        }

    async def structured_output(
        self,
        output_model: Type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        raise NotImplementedError("structured_output is not used in telemetry_export_example")
        yield {}  # pragma: no cover


def _load_offline_model() -> tuple[Model, str, str]:
    """Use cookbook.presets.create_model('mock') when available, otherwise fallback."""
    try:
        from cookbook import presets  # type: ignore[attr-defined]

        create_model = getattr(presets, "create_model", None)
        if callable(create_model):
            candidate = create_model("mock")
            if isinstance(candidate, Model):
                cfg = candidate.get_config() or {}
                model_id = str(cfg.get("model_id", "mock/deterministic-cookbook-v1"))
                if not model_id.startswith("mock/"):
                    model_id = "mock/deterministic-cookbook-v1"
                return candidate, model_id, "mock"
    except Exception:
        pass
    return _OfflineTelemetryDemoModel(), "mock/deterministic-cookbook-v1", "mock"


def run_example(mode: str = "memory") -> int:
    if mode == "langfuse-dryrun":
        pk = os.getenv("LANGFUSE_PUBLIC_KEY") or "pk-lf-dryrun-example"
        sk = os.getenv("LANGFUSE_SECRET_KEY") or "sk-lf-dryrun-example"
        host = os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com"
        _, langfuse_config, _ = configure_strands_telemetry(
            mode="langfuse",
            langfuse_public_key=pk,
            langfuse_secret_key=sk,
            langfuse_host=host,
            dry_run=True,
        )
        print("=== Langfuse Dry-Run Configuration (No Network Call) ===")
        print(json.dumps(langfuse_config.to_dict(), indent=2))
        print()
        # Capture spans locally in memory so the dry-run still demonstrates real OTel span capture.
        _, active_config, exporter = configure_strands_telemetry(mode="memory")
    else:
        _, active_config, exporter = configure_strands_telemetry(mode=mode)

    model, model_id, provider = _load_offline_model()
    agent = Agent(
        model=model,
        tools=[estimate_llm_cost, compare_bedrock_vs_local_cost],
        callback_handler=None,
    )

    prompt = (
        "Compare the estimated cost of 2000 input tokens and 500 output tokens "
        "on Bedrock Claude Sonnet 4 versus local Ollama qwen3:8b for 1000 monthly runs."
    )
    t0 = time.perf_counter()
    result = agent(prompt)
    measured_wall_ms = (time.perf_counter() - t0) * 1000.0

    reporter = CostLatencyReporter(monthly_runs=1000)
    reporter.add_from_agent_result(
        result,
        model_id=model_id,
        provider=provider,
        execution_mode="mock_offline",
        measured_wall_ms=measured_wall_ms,
        notes="Offline telemetry demo run (harness/pipeline overhead only; not live LLM inference).",
    )
    for projected_model in (
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.amazon.nova-lite-v1:0",
        "ollama/qwen3:8b",
        "mlx/mlx-community/Qwen2.5-7B-Instruct-4bit",
    ):
        reporter.add_pricing_scenario(
            model_id=projected_model,
            input_tokens=2000,
            output_tokens=500,
            execution_mode="unexecuted",
        )

    print("=== Active Telemetry Configuration ===")
    print(json.dumps(active_config.to_dict(), indent=2))
    print()

    if exporter is not None:
        spans = summarize_spans(exporter.get_finished_spans())
        print(f"=== Captured OpenTelemetry Spans ({len(spans)}) ===")
        print(json.dumps(spans, indent=2))
        print()

    print("=== Agent Response ===")
    print(str(result).strip())
    print()

    print(reporter.to_markdown())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an offline Strands Agent with OpenTelemetry + FinOps reporting."
    )
    parser.add_argument(
        "--mode",
        choices=("memory", "console", "langfuse-dryrun"),
        default="memory",
        help="Telemetry mode to demonstrate (default: memory).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_example(mode=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
