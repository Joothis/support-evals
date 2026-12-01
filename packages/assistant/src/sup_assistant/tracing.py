"""OpenTelemetry setup: one trace per assistant request, one span per retrieval, LLM call and tool call.

Traces go to any OTLP/HTTP endpoint. Self-hosted Arize Phoenix (deploy/phoenix-compose.yaml):

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006

Span attributes follow the OpenInference conventions Phoenix renders (`openinference.span.kind`,
`input.value`, `output.value`, `llm.model_name`, token counts). With no endpoint configured, tracing
is a no-op: the assistant only uses the OTel API.
"""

from __future__ import annotations

import os

from opentelemetry import trace

_configured = False


def tracer() -> trace.Tracer:
    return trace.get_tracer("sup_assistant")


def setup_tracing(service_name: str = "sup-assistant", endpoint: str | None = None) -> bool:
    """Configure an OTLP exporter if an endpoint is set. Returns True if tracing is active."""
    global _configured
    endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if _configured or not endpoint:
        return _configured
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    url = endpoint.rstrip("/")
    if not url.endswith("/v1/traces"):
        url += "/v1/traces"
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    trace.set_tracer_provider(provider)
    _configured = True
    return True
