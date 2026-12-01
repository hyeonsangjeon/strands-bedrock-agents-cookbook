"""CLI runner for the Strands Bedrock Agents Cookbook presets and 10 use cases."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from dotenv import load_dotenv

from cookbook.presets import PRESET_REGISTRY, probe_local_runtime, resolve_preset
from cookbook.use_cases import USE_CASE_CATALOG, run_all_use_cases, run_use_case


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strands-cookbook",
        description="Run Strands Bedrock Agents Cookbook use cases (mock, ollama, mlx, or bedrock).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help=(
            "Model preset name (default: STRANDS_MODEL_PRESET env var or 'mock'). "
            f"Choices: {', '.join(PRESET_REGISTRY.keys())}"
        ),
    )
    parser.add_argument(
        "--use-case",
        default=None,
        help="Run a single use case by ID (e.g. uc01_web_scraping or uc01). Omit to run all 10.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Explicitly run all 10 cookbook use cases (default when --use-case is omitted).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all model presets and cookbook use cases without executing them.",
    )
    parser.add_argument(
        "--probe-local",
        action="store_true",
        help="Probe local Ollama and MLX loopback runtimes and print honest availability status.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for generated artifacts (defaults to an isolated temp directory).",
    )
    return parser


def _print_list(as_json: bool) -> None:
    payload: dict[str, Any] = {
        "presets": {
            name: {
                "provider": p.provider,
                "model_id": p.model_id,
                "default_endpoint": p.default_endpoint,
                "requires_aws": p.requires_aws,
                "execution_mode": p.execution_mode,
                "description": p.description,
            }
            for name, p in PRESET_REGISTRY.items()
        },
        "use_cases": list(USE_CASE_CATALOG.values()),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return

    print("=== Model Presets ===")
    for name, p in PRESET_REGISTRY.items():
        aws_tag = "AWS" if p.requires_aws else "Local/Offline"
        endpoint_str = f" @ {p.default_endpoint}" if p.default_endpoint else ""
        print(f"  - {name:22s} [{p.execution_mode:12s}] ({aws_tag}) -> {p.model_id}{endpoint_str}")

    print("\n=== Cookbook Use Cases (10) ===")
    for meta in USE_CASE_CATALOG.values():
        print(f"  [{meta['number']:02d}] {meta['id']:28s} - {meta['title']}")


def _print_probe(as_json: bool) -> None:
    results = {
        "ollama": probe_local_runtime("ollama"),
        "mlx": probe_local_runtime("mlx"),
    }
    if as_json:
        print(json.dumps(results, indent=2))
        return

    print("=== Local Runtime Probe (Strict Loopback Only) ===")
    for backend, info in results.items():
        status = "AVAILABLE" if info["available"] else "UNAVAILABLE"
        print(f"  - {backend:6s} [{status}] {info['endpoint']} | {info['note']}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        _print_list(args.as_json)
        return 0

    if args.probe_local:
        _print_probe(args.as_json)
        return 0

    try:
        resolved = resolve_preset(args.preset)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.use_case:
        try:
            result = run_use_case(
                args.use_case,
                preset=resolved.name,
                output_dir=args.output_dir,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        if args.as_json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"[{result['number']:02d}] {result['use_case_id']} | status={result['status']} | "
                f"mode={result['execution_mode']} | tools={result['tools_invoked']} | "
                f"tokens={result['tokens']['total_tokens']} | wall={result['measured_wall_ms']}ms"
            )
            print(f"    preview: {result['response_preview']}")
            if result["artifacts"]:
                print(f"    artifacts: {', '.join(result['artifacts'])}")
        return 0 if result["status"] == "ok" else 1

    results = run_all_use_cases(preset=resolved.name, output_dir=args.output_dir)
    passed = sum(1 for r in results if r["status"] == "ok")
    envelope = {
        "preset": resolved.name,
        "model_id": resolved.model_id,
        "execution_mode": resolved.execution_mode,
        "total": len(results),
        "passed": passed,
        "results": results,
    }
    if args.as_json:
        print(json.dumps(envelope, indent=2))
    else:
        print(
            f"=== Strands Cookbook Run ({resolved.name} / {resolved.execution_mode}): "
            f"{passed}/{len(results)} passed ==="
        )
        for item in results:
            print(
                f"  [{item['number']:02d}] {item['use_case_id']:28s} | {item['status']} | "
                f"tools={len(item['tools_invoked'])} | tokens={item['tokens']['total_tokens']:4d} | "
                f"{item['measured_wall_ms']:6.2f}ms"
            )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
