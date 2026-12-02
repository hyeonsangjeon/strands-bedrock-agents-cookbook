"""Model presets, strict loopback validation, local runtime probing, and offline mock model.

Supports zero-AWS execution via ``mock`` (deterministic offline Strands Model),
local ``ollama`` and Apple Silicon ``mlx`` (strict loopback endpoints only),
and Amazon ``bedrock`` (Claude 4 / 3.7 / Haiku and Amazon Nova).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import ipaddress
import json
import os
import shutil
import socket
from collections.abc import AsyncGenerator, AsyncIterable
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

T = TypeVar("T", bound=BaseModel)

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_MLX_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_AWS_REGION = "us-west-2"


@dataclass(frozen=True)
class ModelPreset:
    """Declarative specification for a Strands model preset."""

    name: str
    provider: str  # mock | ollama | mlx | bedrock
    model_id: str
    description: str
    default_endpoint: str | None
    requires_aws: bool
    execution_mode: str  # mock_offline | live_ollama | live_mlx | live_bedrock


PRESET_REGISTRY: dict[str, ModelPreset] = {
    "mock": ModelPreset(
        name="mock",
        provider="mock",
        model_id="mock/deterministic-cookbook-v1",
        description="Deterministic offline mock Strands Model (zero AWS, zero network).",
        default_endpoint=None,
        requires_aws=False,
        execution_mode="mock_offline",
    ),
    "ollama": ModelPreset(
        name="ollama",
        provider="ollama",
        model_id="qwen3:8b",
        description="Local Ollama server (defaults to qwen3:8b on loopback).",
        default_endpoint=DEFAULT_OLLAMA_HOST,
        requires_aws=False,
        execution_mode="live_ollama",
    ),
    "ollama-qwen3": ModelPreset(
        name="ollama-qwen3",
        provider="ollama",
        model_id="qwen3:8b",
        description="Local Ollama Qwen3 8B on loopback.",
        default_endpoint=DEFAULT_OLLAMA_HOST,
        requires_aws=False,
        execution_mode="live_ollama",
    ),
    "ollama-llama3.2": ModelPreset(
        name="ollama-llama3.2",
        provider="ollama",
        model_id="llama3.2:latest",
        description="Local Ollama Llama 3.2 on loopback.",
        default_endpoint=DEFAULT_OLLAMA_HOST,
        requires_aws=False,
        execution_mode="live_ollama",
    ),
    "ollama-deepseek-r1": ModelPreset(
        name="ollama-deepseek-r1",
        provider="ollama",
        model_id="deepseek-r1:8b",
        description="Local Ollama DeepSeek-R1 8B reasoning model on loopback.",
        default_endpoint=DEFAULT_OLLAMA_HOST,
        requires_aws=False,
        execution_mode="live_ollama",
    ),
    "mlx": ModelPreset(
        name="mlx",
        provider="mlx",
        model_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        description="Local Apple Silicon MLX OpenAI-compatible server on loopback.",
        default_endpoint=DEFAULT_MLX_BASE_URL,
        requires_aws=False,
        execution_mode="live_mlx",
    ),
    "mlx-qwen2.5": ModelPreset(
        name="mlx-qwen2.5",
        provider="mlx",
        model_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        description="Local Apple Silicon MLX Qwen2.5-7B-Instruct-4bit on loopback.",
        default_endpoint=DEFAULT_MLX_BASE_URL,
        requires_aws=False,
        execution_mode="live_mlx",
    ),
    "mlx-deepseek-r1": ModelPreset(
        name="mlx-deepseek-r1",
        provider="mlx",
        model_id="mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
        description="Local Apple Silicon MLX DeepSeek-R1-Distill-Qwen-7B-4bit reasoning model.",
        default_endpoint=DEFAULT_MLX_BASE_URL,
        requires_aws=False,
        execution_mode="live_mlx",
    ),
    "bedrock": ModelPreset(
        name="bedrock",
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        description="Amazon Bedrock default preset (Claude Sonnet 4).",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-claude-4": ModelPreset(
        name="bedrock-claude-4",
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        description="Amazon Bedrock Anthropic Claude Sonnet 4.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-claude-3.7": ModelPreset(
        name="bedrock-claude-3.7",
        provider="bedrock",
        model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        description="Amazon Bedrock Anthropic Claude 3.7 Sonnet.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-claude-haiku": ModelPreset(
        name="bedrock-claude-haiku",
        provider="bedrock",
        model_id="us.anthropic.claude-3-5-haiku-20241022-v1:0",
        description="Amazon Bedrock Anthropic Claude 3.5 Haiku.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-nova-pro": ModelPreset(
        name="bedrock-nova-pro",
        provider="bedrock",
        model_id="us.amazon.nova-pro-v1:0",
        description="Amazon Bedrock Amazon Nova Pro.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-nova-lite": ModelPreset(
        name="bedrock-nova-lite",
        provider="bedrock",
        model_id="us.amazon.nova-lite-v1:0",
        description="Amazon Bedrock Amazon Nova Lite.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
    "bedrock-nova-micro": ModelPreset(
        name="bedrock-nova-micro",
        provider="bedrock",
        model_id="us.amazon.nova-micro-v1:0",
        description="Amazon Bedrock Amazon Nova Micro.",
        default_endpoint=None,
        requires_aws=True,
        execution_mode="live_bedrock",
    ),
}


def validate_loopback_url(url: str) -> str:
    """Validate that a local runtime URL strictly targets a loopback address.

    Allows only ``http`` or ``https`` schemes targeting ``localhost`` (case-insensitive)
    or an IP literal whose ``is_loopback`` property is True (``127.0.0.0/8``, ``::1``).
    Rejects embedded credentials, non-HTTP(S) schemes, empty hosts, and any non-loopback
    host (including ``0.0.0.0``, cloud metadata IPs, RFC1918 addresses, and external domains).

    Raises:
        ValueError: If the URL fails loopback validation.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Loopback URL must be a non-empty string.")

    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Loopback URL must not contain whitespace: {url!r}")

    parsed = urlparse(cleaned)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"Loopback URL must use http or https scheme, got {parsed.scheme!r}: {url!r}"
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"Loopback URL must not contain embedded credentials: {url!r}")

    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Loopback URL has an invalid port: {url!r}") from exc

    host = parsed.hostname
    if not host:
        raise ValueError(f"Loopback URL must include a host: {url!r}")

    if host.lower() == "localhost":
        return cleaned

    if "%" in host:
        raise ValueError(f"Loopback URL host must not contain a zone identifier: {host!r}")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"Local runtime URL must target localhost or a loopback IP (127.0.0.0/8, ::1), "
            f"got host {host!r}"
        ) from exc

    if not ip.is_loopback:
        raise ValueError(
            f"Local runtime URL IP {host!r} is not a loopback address "
            "(only 127.0.0.0/8 and ::1 are permitted)."
        )

    return cleaned


def probe_local_runtime(
    backend: str,
    endpoint: str | None = None,
    timeout: float = 0.5,
) -> dict[str, Any]:
    """Probe whether a local Ollama or MLX runtime binary and loopback server are reachable."""
    normalized = backend.strip().lower()
    if normalized not in {"ollama", "mlx"}:
        raise ValueError(f"Unsupported local backend {backend!r}. Expected 'ollama' or 'mlx'.")

    if normalized == "ollama":
        resolved_endpoint = endpoint or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
        binary_found = shutil.which("ollama") is not None
        start_hint = "ollama serve"
    else:
        resolved_endpoint = endpoint or os.getenv("MLX_BASE_URL") or DEFAULT_MLX_BASE_URL
        binary_found = (
            importlib.util.find_spec("mlx_lm") is not None
            or shutil.which("mlx_lm.server") is not None
        )
        start_hint = (
            "python -m mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080"
        )

    validated = validate_loopback_url(resolved_endpoint)
    parsed = urlparse(validated)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    server_reachable = False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            server_reachable = True
    except OSError:
        server_reachable = False

    available = server_reachable
    if server_reachable:
        note = f"{normalized} loopback server reachable at {host}:{port}."
    elif binary_found:
        note = (
            f"{normalized} runtime installed, but loopback server is not listening on "
            f"{host}:{port} (start with: {start_hint})."
        )
    else:
        note = (
            f"{normalized} runtime not detected and no loopback server listening on "
            f"{host}:{port}."
        )

    return {
        "backend": normalized,
        "endpoint": validated,
        "binary_found": binary_found,
        "server_reachable": server_reachable,
        "available": available,
        "note": note,
    }


def resolve_preset(
    preset: str | None = None,
    *,
    model_id: str | None = None,
    endpoint: str | None = None,
) -> ModelPreset:
    """Resolve a preset name and environment overrides into a validated ModelPreset."""
    preset_name = (preset or os.getenv("STRANDS_MODEL_PRESET") or "mock").strip().lower()
    if preset_name not in PRESET_REGISTRY:
        valid = ", ".join(sorted(PRESET_REGISTRY))
        raise ValueError(f"Unknown model preset {preset_name!r}. Valid presets: {valid}")

    base = PRESET_REGISTRY[preset_name]

    if base.provider == "ollama":
        raw_endpoint = endpoint or os.getenv("OLLAMA_HOST") or base.default_endpoint
        assert raw_endpoint is not None
        resolved_endpoint: str | None = validate_loopback_url(raw_endpoint)
        env_model = os.getenv("OLLAMA_MODEL") if base.name == "ollama" else None
        resolved_model_id = model_id or env_model or base.model_id
    elif base.provider == "mlx":
        raw_endpoint = endpoint or os.getenv("MLX_BASE_URL") or base.default_endpoint
        assert raw_endpoint is not None
        resolved_endpoint = validate_loopback_url(raw_endpoint)
        env_model = os.getenv("MLX_MODEL") if base.name == "mlx" else None
        resolved_model_id = model_id or env_model or base.model_id
    elif base.provider == "bedrock":
        resolved_endpoint = endpoint or base.default_endpoint
        resolved_model_id = model_id or base.model_id
    else:
        resolved_endpoint = None
        resolved_model_id = model_id or base.model_id

    return dataclasses.replace(
        base,
        model_id=resolved_model_id,
        default_endpoint=resolved_endpoint,
    )


class DeterministicMockModel(Model):
    """Deterministic offline Strands Model for testing and zero-AWS demos.

    Implements Strands 1.x streaming events so real ``strands.Agent`` loops execute
    attached ``@tool`` functions, accumulate real ``EventLoopMetrics``, and return a
    concise deterministic summary clearly marked as ``mock_offline``.
    """

    def __init__(
        self,
        model_id: str = "mock/deterministic-cookbook-v1",
        *,
        tool_arg_overrides: dict[str, dict[str, Any]] | None = None,
        max_tool_calls: int = 3,
        canned_response: str | None = None,
        **model_config: Any,
    ) -> None:
        self.config: dict[str, Any] = {"model_id": model_id, **model_config}
        self.tool_arg_overrides: dict[str, dict[str, Any]] = dict(tool_arg_overrides or {})
        self.max_tool_calls = max(0, int(max_tool_calls))
        self.canned_response = canned_response

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    @staticmethod
    def _collect_called_tools(messages: Messages) -> list[str]:
        called: list[str] = []
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            for block in msg.get("content", []):
                if isinstance(block, dict) and "toolUse" in block:
                    tool_use = block["toolUse"]
                    name = tool_use.get("name")
                    if isinstance(name, str):
                        called.append(name)
        return called

    @staticmethod
    def _collect_tool_results(messages: Messages) -> list[str]:
        snippets: list[str] = []
        for msg in messages:
            for block in msg.get("content", []):
                if not isinstance(block, dict) or "toolResult" not in block:
                    continue
                result = block["toolResult"]
                for item in result.get("content", []):
                    if isinstance(item, dict) and "text" in item:
                        snippets.append(str(item["text"]).strip())
                    elif isinstance(item, dict) and "json" in item:
                        snippets.append(json.dumps(item["json"], ensure_ascii=False))
        return snippets

    @staticmethod
    def _extract_last_user_text(messages: Messages) -> str:
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            texts = [
                str(block["text"]).strip()
                for block in msg.get("content", [])
                if isinstance(block, dict) and "text" in block
            ]
            if texts:
                return " ".join(texts)
        return ""

    @staticmethod
    def _default_value_for_property(key: str, prop: dict[str, Any], user_text: str) -> Any:
        if "default" in prop and prop["default"] is not None:
            return prop["default"]
        if "enum" in prop and prop["enum"]:
            return prop["enum"][0]

        prop_type = prop.get("type")
        if isinstance(prop_type, list):
            non_null = [t for t in prop_type if t != "null"]
            prop_type = non_null[0] if non_null else "string"

        if not prop_type and "anyOf" in prop:
            for option in prop["anyOf"]:
                opt_type = option.get("type")
                if opt_type and opt_type != "null":
                    prop_type = opt_type
                    break

        lower_key = key.lower()
        if prop_type == "integer":
            if "token" in lower_key:
                return 1000
            if "window" in lower_key:
                return 20
            if "limit" in lower_key:
                return 5
            return int(prop.get("minimum", 1))
        if prop_type == "number":
            return float(prop.get("minimum", 1.0))
        if prop_type == "boolean":
            return False
        if prop_type == "array":
            return []
        if prop_type == "object":
            return {}

        # String or untyped fallback with parameter-name heuristics
        if any(tok in lower_key for tok in ("query", "prompt", "question", "topic", "message")):
            return user_text[:200] if user_text else "cookbook query"
        if lower_key in {"expression", "expr"}:
            return "(180 - 100) / 100 * 100"
        if lower_key in {"code", "script"}:
            return "print('mock_offline python_repl executed')"
        if lower_key in {"ticker", "symbol"}:
            return "AMZN"
        if lower_key == "county":
            return "Travis County"
        if lower_key == "state":
            return "TX"
        if lower_key == "url":
            return "https://news.ycombinator.com/news"
        if lower_key == "model_id":
            return "us.anthropic.claude-sonnet-4-20250514-v1:0"
        return f"mock_{key}"

    def _build_tool_args(self, tool_spec: ToolSpec, user_text: str) -> dict[str, Any]:
        tool_name = tool_spec["name"]
        schema = tool_spec.get("inputSchema", {}).get("json", {})
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        required = schema.get("required", []) if isinstance(schema, dict) else []

        args: dict[str, Any] = dict(self.tool_arg_overrides.get(tool_name, {}))
        for key in required:
            if key not in args:
                prop = properties.get(key, {})
                args[key] = self._default_value_for_property(key, prop, user_text)
        return args

    @staticmethod
    def _estimate_tokens(text: str, floor: int) -> int:
        return max(floor, len(text) // 4 + 8)

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        model_state: dict[str, Any] | None = None,
        dynamic_trailing_blocks: int = 0,
        cancel_signal: Any = None,
        agent_metadata: Any = None,
        structured_output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        del (
            system_prompt_content,
            invocation_state,
            model_state,
            dynamic_trailing_blocks,
            cancel_signal,
            agent_metadata,
            structured_output_model,
            kwargs,
        )

        called_tools = self._collect_called_tools(messages)
        called_set = set(called_tools)
        user_text = self._extract_last_user_text(messages)
        prompt_basis = f"{system_prompt or ''}\n{user_text}\n{len(messages)}"

        next_spec: ToolSpec | None = None
        if tool_specs and len(called_tools) < self.max_tool_calls:
            if isinstance(tool_choice, dict) and "tool" in tool_choice:
                forced_name = tool_choice["tool"].get("name")
                for spec in tool_specs:
                    if spec["name"] == forced_name and forced_name not in called_set:
                        next_spec = spec
                        break
            if next_spec is None:
                for spec in tool_specs:
                    if spec["name"] not in called_set:
                        next_spec = spec
                        break

        if next_spec is not None:
            tool_name = next_spec["name"]
            tool_use_id = f"mock-tool-{len(called_tools) + 1}-{tool_name}"
            args = self._build_tool_args(next_spec, user_text)
            args_json = json.dumps(args, ensure_ascii=False)

            input_tokens = self._estimate_tokens(prompt_basis, floor=24)
            output_tokens = self._estimate_tokens(args_json + tool_name, floor=16)

            yield {"messageStart": {"role": "assistant"}}
            yield {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": tool_use_id, "name": tool_name}},
                }
            }
            yield {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": args_json}},
                }
            }
            yield {"contentBlockStop": {"contentBlockIndex": 0}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            yield {
                "metadata": {
                    "usage": {
                        "inputTokens": input_tokens,
                        "outputTokens": output_tokens,
                        "totalTokens": input_tokens + output_tokens,
                    },
                    "metrics": {"latencyMs": 1},
                }
            }
            return

        tool_results = self._collect_tool_results(messages)
        if self.canned_response is not None:
            response_text = self.canned_response
        elif tool_results:
            digest = " | ".join(snippet[:180] for snippet in tool_results[-3:])
            response_text = (
                f"[mock_offline] Completed {len(called_tools)} tool call(s) "
                f"({', '.join(called_tools)}). Summary: {digest}"
            )
        else:
            snippet = user_text[:140] if user_text else "cookbook request"
            response_text = (
                f"[mock_offline] Deterministic response from {self.config['model_id']} "
                f"for request: {snippet}"
            )

        input_tokens = self._estimate_tokens(prompt_basis + "".join(tool_results), floor=32)
        output_tokens = self._estimate_tokens(response_text, floor=20)

        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}}
        yield {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": response_text},
            }
        }
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {
            "metadata": {
                "usage": {
                    "inputTokens": input_tokens,
                    "outputTokens": output_tokens,
                    "totalTokens": input_tokens + output_tokens,
                },
                "metrics": {"latencyMs": 1},
            }
        }

    async def structured_output(
        self,
        output_model: type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        del system_prompt, kwargs
        user_text = self._extract_last_user_text(prompt)
        schema = output_model.model_json_schema()
        properties = schema.get("properties", {})
        payload = {
            field_name: self._default_value_for_property(field_name, prop, user_text)
            for field_name, prop in properties.items()
        }
        instance = output_model.model_validate(payload)
        yield {"output": instance}


def create_model(
    preset: str | None = None,
    *,
    model_id: str | None = None,
    endpoint: str | None = None,
    region_name: str | None = None,
    extended_thinking: bool = False,
    thinking_budget: int = 5000,
    tool_arg_overrides: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> Model:
    """Create a configured Strands Model instance for mock, ollama, mlx, or bedrock presets."""
    resolved = resolve_preset(preset, model_id=model_id, endpoint=endpoint)

    if resolved.provider == "mock":
        return DeterministicMockModel(
            model_id=resolved.model_id,
            tool_arg_overrides=tool_arg_overrides,
            **kwargs,
        )

    if resolved.provider == "ollama":
        assert resolved.default_endpoint is not None
        host = validate_loopback_url(resolved.default_endpoint)
        try:
            from strands.models.ollama import OllamaModel
        except ImportError as exc:
            raise ImportError(
                "Ollama preset requires the 'ollama' optional dependency. "
                "Install it with: uv sync --extra ollama"
            ) from exc

        ollama_kwargs = dict(kwargs)
        ollama_kwargs.pop("streaming", None)
        return OllamaModel(host=host, model_id=resolved.model_id, **ollama_kwargs)

    if resolved.provider == "mlx":
        assert resolved.default_endpoint is not None
        base_url = validate_loopback_url(resolved.default_endpoint)
        try:
            from strands.models.openai import OpenAIModel
        except ImportError as exc:
            raise ImportError(
                "MLX preset requires the 'mlx' (OpenAI-compatible) optional dependency. "
                "Install it with: uv sync --extra mlx"
            ) from exc

        mlx_kwargs = dict(kwargs)
        client_args = dict(mlx_kwargs.pop("client_args", None) or {})
        client_args.setdefault("base_url", base_url)
        client_args.setdefault("api_key", "mlx-local")

        if "streaming" in mlx_kwargs:
            streaming_val = mlx_kwargs.pop("streaming")
            mlx_kwargs.setdefault("stream", streaming_val)

        params = dict(mlx_kwargs.pop("params", None) or {})
        for param_key in ("temperature", "max_tokens", "top_p"):
            if param_key in mlx_kwargs:
                params.setdefault(param_key, mlx_kwargs.pop(param_key))
        if params:
            mlx_kwargs["params"] = params

        return OpenAIModel(
            client_args=client_args,
            model_id=resolved.model_id,
            **mlx_kwargs,
        )

    # Amazon Bedrock provider
    from strands.models.bedrock import BedrockModel

    bedrock_kwargs = dict(kwargs)
    region = (
        region_name
        or os.getenv("AWS_DEFAULT_REGION")
        or os.getenv("AWS_REGION")
        or DEFAULT_AWS_REGION
    )

    if extended_thinking:
        additional_fields = dict(bedrock_kwargs.pop("additional_request_fields", None) or {})
        additional_fields.setdefault(
            "thinking",
            {"type": "enabled", "budget_tokens": thinking_budget},
        )
        if any(tag in resolved.model_id for tag in ("claude-sonnet-4", "claude-opus-4", "claude-4")):
            additional_fields.setdefault(
                "anthropic_beta",
                ["interleaved-thinking-2025-05-14"],
            )
        bedrock_kwargs["additional_request_fields"] = additional_fields

    return BedrockModel(
        model_id=resolved.model_id,
        region_name=region,
        **bedrock_kwargs,
    )
