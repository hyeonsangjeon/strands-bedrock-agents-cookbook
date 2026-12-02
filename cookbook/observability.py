"""OpenTelemetry and Langfuse OTLP observability helpers for Strands Agents.

Supports four modes:
- ``memory``: Offline ``InMemorySpanExporter`` for deterministic tests & local inspection.
- ``console``: ``StrandsTelemetry.setup_console_exporter()`` for terminal trace debugging.
- ``otlp``: Standard OTLP/HTTP trace export (default ``http://127.0.0.1:4318/v1/traces``).
- ``langfuse``: Langfuse OTLP ingestion with RFC 7617 Basic Auth headers and redaction.
"""

from __future__ import annotations

import base64
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

from opentelemetry import propagate
from opentelemetry import trace as trace_api
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from strands.telemetry import StrandsTelemetry
from strands.telemetry import tracer as strands_tracer

DEFAULT_SERVICE_NAME = "strands-bedrock-agents-cookbook"
DEFAULT_OTLP_ENDPOINT = "http://127.0.0.1:4318/v1/traces"
DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"

VALID_TELEMETRY_MODES: frozenset[str] = frozenset({"memory", "console", "otlp", "langfuse"})

_SENSITIVE_KEY_RE = re.compile(r"secret|token|authorization|password|key", re.IGNORECASE)
_SENSITIVE_HEADER_RE = re.compile(
    r"authorization|secret|token|password|key|cookie|credential|auth",
    re.IGNORECASE,
)
_AUTH_SCHEME_RE = re.compile(r"^(Basic|Bearer)\s+.+$", re.IGNORECASE)
_LANGFUSE_SECRET_VALUE_RE = re.compile(r"\bsk-lf-[A-Za-z0-9._-]+\b")


@dataclass(frozen=True)
class TelemetryConfig:
    """Sanitized summary of an active or dry-run Strands telemetry configuration."""

    mode: str
    service_name: str
    otlp_endpoint: str | None
    headers_configured: bool
    redacted_headers: dict[str, str]
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_http_url(url: str, *, label: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"{label} must be a valid http:// or https:// URL with a host, got {url!r}"
        )
    return cleaned


def build_langfuse_otlp_endpoint(host: str | None = None) -> str:
    """Normalize a Langfuse host URL into its base OTLP endpoint ``{host}/api/public/otel``."""
    raw_host = DEFAULT_LANGFUSE_HOST if host is None else host
    validated = _validate_http_url(raw_host, label="langfuse_host").rstrip("/")
    if validated.endswith("/api/public/otel/v1/traces"):
        return validated[: -len("/v1/traces")]
    if validated.endswith("/api/public/otel"):
        return validated
    return f"{validated}/api/public/otel"


def build_langfuse_otlp_headers(public_key: str, secret_key: str) -> dict[str, str]:
    """Build RFC 7617 Basic Auth OTLP headers for Langfuse ingestion."""
    pk = public_key.strip() if isinstance(public_key, str) else ""
    sk = secret_key.strip() if isinstance(secret_key, str) else ""
    if not pk or not sk:
        raise ValueError(
            "Both Langfuse public_key and secret_key must be non-empty strings "
            "(pass explicitly or set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)."
        )
    encoded = base64.b64encode(f"{pk}:{sk}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {encoded}"}


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of HTTP headers with Authorization and secret values masked."""
    redacted: dict[str, str] = {}
    for key, value in headers.items():
        if _SENSITIVE_HEADER_RE.search(key):
            match = _AUTH_SCHEME_RE.match(value.strip()) if isinstance(value, str) else None
            if match:
                scheme = match.group(1)
                redacted[key] = f"{scheme} ***REDACTED***"
            else:
                redacted[key] = "***REDACTED***"
        else:
            redacted[key] = value
    return redacted


def _normalize_otlp_traces_endpoint(endpoint: str) -> str:
    validated = _validate_http_url(endpoint, label="otlp_endpoint").rstrip("/")
    if validated.endswith("/v1/traces"):
        return validated
    return f"{validated}/v1/traces"


def _create_tracer_provider(service_name: str) -> SDKTracerProvider:
    resource = Resource.create(
        {
            "service.name": service_name.strip() or DEFAULT_SERVICE_NAME,
            "telemetry.sdk.name": "opentelemetry",
            "telemetry.sdk.language": "python",
        }
    )
    return SDKTracerProvider(resource=resource)


def _bind_strands_tracer(provider: SDKTracerProvider) -> None:
    """Register provider globally if unset and bind Strands' cached Tracer to ``provider``."""
    current = trace_api.get_tracer_provider()
    if not isinstance(current, SDKTracerProvider):
        trace_api.set_tracer_provider(provider)
        propagate.set_global_textmap(
            CompositePropagator(
                [
                    W3CBaggagePropagator(),
                    TraceContextTextMapPropagator(),
                ]
            )
        )

    # Strands caches a single Tracer instance in strands.telemetry.tracer._tracer_instance.
    # Rebinding it in place to our SDKTracerProvider guarantees Agent() runs emit spans to
    # the active provider across isolated calls/tests without OTel override or re-instrument warnings.
    if strands_tracer._tracer_instance is None:
        tracer_instance = strands_tracer.get_tracer()
    else:
        tracer_instance = strands_tracer._tracer_instance
    tracer_instance.tracer_provider = provider
    tracer_instance.tracer = provider.get_tracer(tracer_instance.service_name)


def configure_strands_telemetry(
    mode: str = "memory",
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    otlp_endpoint: str | None = None,
    langfuse_public_key: str | None = None,
    langfuse_secret_key: str | None = None,
    langfuse_host: str | None = None,
    tracer_provider: SDKTracerProvider | None = None,
    dry_run: bool = False,
) -> tuple[StrandsTelemetry, TelemetryConfig, Any]:
    """Configure Strands OpenTelemetry export for memory, console, OTLP, or Langfuse.

    Returns:
        ``(telemetry, config, exporter)`` where ``exporter`` is an
        ``InMemorySpanExporter`` in ``memory`` mode and ``None`` otherwise.
    """
    if mode not in VALID_TELEMETRY_MODES:
        allowed = ", ".join(sorted(VALID_TELEMETRY_MODES))
        raise ValueError(f"Unsupported telemetry mode {mode!r}. Expected one of: {allowed}")

    resolved_service_name = service_name.strip() or DEFAULT_SERVICE_NAME
    provider = tracer_provider or _create_tracer_provider(resolved_service_name)
    telemetry = StrandsTelemetry(tracer_provider=provider)

    if mode == "memory":
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        if not dry_run:
            _bind_strands_tracer(provider)
        config = TelemetryConfig(
            mode="memory",
            service_name=resolved_service_name,
            otlp_endpoint=None,
            headers_configured=False,
            redacted_headers={},
            dry_run=dry_run,
        )
        return telemetry, config, exporter

    if mode == "console":
        if not dry_run:
            telemetry.setup_console_exporter()
            _bind_strands_tracer(provider)
        config = TelemetryConfig(
            mode="console",
            service_name=resolved_service_name,
            otlp_endpoint=None,
            headers_configured=False,
            redacted_headers={},
            dry_run=dry_run,
        )
        return telemetry, config, None

    if mode == "otlp":
        raw_endpoint = (
            otlp_endpoint
            if otlp_endpoint is not None
            else (os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or DEFAULT_OTLP_ENDPOINT)
        )
        resolved_endpoint = _normalize_otlp_traces_endpoint(raw_endpoint)
        if not dry_run:
            telemetry.setup_otlp_exporter(endpoint=resolved_endpoint)
            _bind_strands_tracer(provider)
        config = TelemetryConfig(
            mode="otlp",
            service_name=resolved_service_name,
            otlp_endpoint=resolved_endpoint,
            headers_configured=False,
            redacted_headers={},
            dry_run=dry_run,
        )
        return telemetry, config, None

    # mode == "langfuse"
    pk = (
        langfuse_public_key
        if langfuse_public_key is not None
        else os.getenv("LANGFUSE_PUBLIC_KEY", "")
    )
    sk = (
        langfuse_secret_key
        if langfuse_secret_key is not None
        else os.getenv("LANGFUSE_SECRET_KEY", "")
    )
    host = (
        langfuse_host
        if langfuse_host is not None
        else os.getenv("LANGFUSE_HOST")
    )

    headers = build_langfuse_otlp_headers(pk, sk)
    base_endpoint = build_langfuse_otlp_endpoint(host)
    traces_endpoint = f"{base_endpoint}/v1/traces"

    if not dry_run:
        telemetry.setup_otlp_exporter(endpoint=traces_endpoint, headers=headers)
        _bind_strands_tracer(provider)

    config = TelemetryConfig(
        mode="langfuse",
        service_name=resolved_service_name,
        otlp_endpoint=traces_endpoint,
        headers_configured=True,
        redacted_headers=redact_headers(headers),
        dry_run=dry_run,
    )
    return telemetry, config, None


def _sanitize_attribute_value(value: Any) -> Any:
    if isinstance(value, str):
        if _AUTH_SCHEME_RE.match(value.strip()):
            return "***REDACTED***"
        return _LANGFUSE_SECRET_VALUE_RE.sub("***REDACTED***", value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_attribute_value(v) for v in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value)


def summarize_spans(spans: Iterable[ReadableSpan]) -> list[dict[str, Any]]:
    """Extract JSON-safe span summaries with secret/token/auth attributes stripped."""
    summaries: list[dict[str, Any]] = []
    for span in spans:
        start_time = getattr(span, "start_time", None)
        end_time = getattr(span, "end_time", None)
        duration_ms: float | None = None
        if start_time is not None and end_time is not None:
            duration_ms = round((end_time - start_time) / 1_000_000.0, 3)

        status_obj = getattr(span, "status", None)
        status_code = getattr(status_obj, "status_code", None)
        status_name = (
            getattr(status_code, "name", None)
            or (str(status_code) if status_code is not None else "UNSET")
        )

        raw_attrs = getattr(span, "attributes", None) or {}
        sanitized_attrs: dict[str, Any] = {}
        for key, value in raw_attrs.items():
            if _SENSITIVE_KEY_RE.search(str(key)):
                continue
            sanitized_attrs[str(key)] = _sanitize_attribute_value(value)

        context = getattr(span, "context", None)
        trace_id = (
            f"{context.trace_id:032x}"
            if context is not None and getattr(context, "trace_id", None) is not None
            else None
        )
        span_id = (
            f"{context.span_id:016x}"
            if context is not None and getattr(context, "span_id", None) is not None
            else None
        )

        summaries.append(
            {
                "name": span.name,
                "status": status_name,
                "duration_ms": duration_ms,
                "trace_id": trace_id,
                "span_id": span_id,
                "attributes": sanitized_attrs,
            }
        )
    return summaries
