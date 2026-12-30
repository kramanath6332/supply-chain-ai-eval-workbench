"""Real OpenTelemetry Tracing for the Google ADK Supply-Chain Multi-Agent Workflow.

Captures native Google ADK GenAI Semantic Convention spans (`invoke_agent`, `call_llm`,
`execute_tool`, token usage, raw prompts/responses) alongside custom Security Gate and
Independent Numerical Critic spans, including full exception stacktraces.

Features:
  - Thread-safe persistent JSONL span export (`logs/traces.jsonl`) with zero extra servers.
  - Optional standard OTLP HTTP export when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured.
  - Parent-child trace waterfall reconstruction (`depth`, `offset_ms`, token totals, errors).
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

DEFAULT_TRACE_FILE = Path(__file__).resolve().parent.parent / "logs" / "traces.jsonl"
_MAX_ATTR_STR_LEN = 6000
_INIT_LOCK = threading.Lock()
_EXPORTER_INSTANCE: Optional["JsonlSpanExporter"] = None
_TRACING_INITIALIZED = False


def _ns_to_iso_utc(ns: Optional[int]) -> str:
    if not ns:
        return ""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat(timespec="milliseconds")


def _safe_value(val: Any) -> Any:
    if isinstance(val, str):
        if len(val) > _MAX_ATTR_STR_LEN:
            return val[:_MAX_ATTR_STR_LEN] + "... [truncated]"
        return val
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, (list, tuple)):
        return [_safe_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _safe_value(v) for k, v in val.items()}
    return _safe_value(str(val))


def _serialize_span(span: ReadableSpan) -> Dict[str, Any]:
    ctx = span.get_span_context()
    parent_id = format(span.parent.span_id, "016x") if span.parent is not None else None
    start_ns = int(span.start_time or 0)
    end_ns = int(span.end_time or start_ns)
    duration_ms = round(max(0, end_ns - start_ns) / 1e6, 2)

    attrs: Dict[str, Any] = {}
    if span.attributes:
        for k, v in span.attributes.items():
            attrs[str(k)] = _safe_value(v)

    events: List[Dict[str, Any]] = []
    for ev in span.events or ():
        ev_attrs = {str(k): _safe_value(v) for k, v in (ev.attributes or {}).items()}
        events.append(
            {
                "name": ev.name,
                "timestamp_ns": int(ev.timestamp or 0),
                "attributes": ev_attrs,
            }
        )

    return {
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_span_id": parent_id,
        "name": span.name,
        "kind": span.kind.name,
        "status_code": span.status.status_code.name,
        "status_description": span.status.description or "",
        "start_ns": start_ns,
        "end_ns": end_ns,
        "start_time_utc": _ns_to_iso_utc(start_ns),
        "end_time_utc": _ns_to_iso_utc(end_ns),
        "duration_ms": duration_ms,
        "attributes": attrs,
        "events": events,
    }


def _is_noisy_http_span(rec: Dict[str, Any]) -> bool:
    name = str(rec.get("name", ""))
    attrs = rec.get("attributes") or {}
    if name.startswith("fastapi."):
        return True
    if "http.request.method" in attrs and not any(
        k.startswith("supply_chain.") or k.startswith("gen_ai.") for k in attrs
    ):
        return True
    return False


class JsonlSpanExporter(SpanExporter):
    """Thread-safe OpenTelemetry SpanExporter persisting spans to JSONL + ring buffer."""

    def __init__(self, trace_file: Path = DEFAULT_TRACE_FILE, buffer_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self._trace_file = Path(trace_file)
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=buffer_size)

    @property
    def trace_file(self) -> Path:
        return self._trace_file

    def set_trace_file(self, trace_file: Path) -> None:
        with self._lock:
            self._trace_file = Path(trace_file)
            self._buffer.clear()

    def clear_buffer(self) -> None:
        with self._lock:
            self._buffer.clear()

    def get_buffered_spans(self, trace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if trace_id is None:
                return list(self._buffer)
            return [s for s in self._buffer if s.get("trace_id") == trace_id]

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            records = [rec for rec in (_serialize_span(s) for s in spans) if not _is_noisy_http_span(rec)]
            if not records:
                return SpanExportResult.SUCCESS
            with self._lock:
                self._trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_file.open("a", encoding="utf-8") as fh:
                    for rec in records:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        self._buffer.append(rec)
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def get_jsonl_exporter() -> Optional[JsonlSpanExporter]:
    return _EXPORTER_INSTANCE


def setup_otel_tracing(trace_file: Optional[Path] = None) -> TracerProvider:
    """Idempotently attach JSONL (+ optional OTLP HTTP) span export to OpenTelemetry."""
    global _EXPORTER_INSTANCE, _TRACING_INITIALIZED
    target_file = Path(trace_file) if trace_file is not None else DEFAULT_TRACE_FILE

    with _INIT_LOCK:
        if _EXPORTER_INSTANCE is None:
            _EXPORTER_INSTANCE = JsonlSpanExporter(trace_file=target_file)
        elif trace_file is not None:
            _EXPORTER_INSTANCE.set_trace_file(target_file)

        current_provider = trace.get_tracer_provider()
        if isinstance(current_provider, TracerProvider):
            provider = current_provider
        else:
            resource = Resource.create(
                {
                    "service.name": "supply-chain-adk-workbench",
                    "service.version": "2.0.0",
                }
            )
            provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(provider)

        if not _TRACING_INITIALIZED:
            provider.add_span_processor(SimpleSpanProcessor(_EXPORTER_INSTANCE))
            otlp_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
            if otlp_endpoint:
                try:
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
                except Exception:
                    pass
            _TRACING_INITIALIZED = True

        return provider


def get_tracer(name: str = "supply_chain_adk_workbench") -> trace.Tracer:
    return trace.get_tracer(name)


def _read_spans_from_file(trace_file: Path) -> List[Dict[str, Any]]:
    path = Path(trace_file)
    if not path.exists():
        return []
    spans: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
                if isinstance(rec, dict) and rec.get("trace_id") and rec.get("span_id"):
                    spans.append(rec)
            except json.JSONDecodeError:
                continue
    return spans


def _int_attr(attrs: Dict[str, Any], key: str) -> int:
    val = attrs.get(key)
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    try:
        return int(float(str(val)))
    except Exception:
        return 0


def _is_llm_span(span: Dict[str, Any]) -> bool:
    name = str(span.get("name", ""))
    op = str((span.get("attributes") or {}).get("gen_ai.operation.name", ""))
    return name == "call_llm" or name.startswith("generate_content") or op in ("chat", "call_llm", "generate_content")


def _is_tool_span(span: Dict[str, Any]) -> bool:
    name = str(span.get("name", ""))
    attrs = span.get("attributes") or {}
    return "execute_tool" in name or "gen_ai.tool.name" in attrs


def _has_error(span: Dict[str, Any]) -> bool:
    if span.get("status_code") == "ERROR":
        return True
    return any(ev.get("name") == "exception" for ev in (span.get("events") or []))


def get_trace_spans(trace_id: str, trace_file: Path = DEFAULT_TRACE_FILE) -> List[Dict[str, Any]]:
    """Return all spans for `trace_id`, sorted chronologically with `depth` and `offset_ms`."""
    if not trace_id:
        return []
    raw_spans = [
        s for s in _read_spans_from_file(trace_file)
        if s.get("trace_id") == trace_id and not _is_noisy_http_span(s)
    ]
    if not raw_spans and _EXPORTER_INSTANCE is not None:
        raw_spans = _EXPORTER_INSTANCE.get_buffered_spans(trace_id=trace_id)
    if not raw_spans:
        return []

    by_id: Dict[str, Dict[str, Any]] = {}
    for s in raw_spans:
        by_id[s["span_id"]] = dict(s)

    ordered = sorted(by_id.values(), key=lambda x: (int(x.get("start_ns", 0)), str(x.get("name", ""))))
    min_start = min(int(s.get("start_ns", 0)) for s in ordered)

    depth_cache: Dict[str, int] = {}

    def _compute_depth(sid: str, visiting: set[str]) -> int:
        if sid in depth_cache:
            return depth_cache[sid]
        if sid in visiting:
            return 0
        span = by_id.get(sid)
        if not span:
            return 0
        pid = span.get("parent_span_id")
        if not pid or pid not in by_id or pid == sid:
            depth_cache[sid] = 0
            return 0
        visiting.add(sid)
        d = _compute_depth(pid, visiting) + 1
        visiting.discard(sid)
        depth_cache[sid] = d
        return d

    for s in ordered:
        s["depth"] = _compute_depth(s["span_id"], set())
        s["offset_ms"] = round(max(0, int(s.get("start_ns", 0)) - min_start) / 1e6, 2)

    return ordered


def load_recent_traces(limit: int = 30, trace_file: Path = DEFAULT_TRACE_FILE) -> List[Dict[str, Any]]:
    """Summarize persisted traces newest-first for the live OpenTelemetry inspector tab."""
    all_spans = [s for s in _read_spans_from_file(trace_file) if not _is_noisy_http_span(s)]
    if not all_spans:
        return []

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_spans:
        grouped.setdefault(s["trace_id"], []).append(s)

    summaries: List[Dict[str, Any]] = []
    for tid, spans in grouped.items():
        dedup = list({s["span_id"]: s for s in spans}.values())
        dedup.sort(key=lambda x: int(x.get("start_ns", 0)))
        min_start = min(int(s.get("start_ns", 0)) for s in dedup)
        max_end = max(int(s.get("end_ns", 0)) for s in dedup)
        root_span = next((s for s in dedup if s.get("name") == "supply_chain.agent_turn"), dedup[0])
        root_attrs = root_span.get("attributes") or {}

        model_name = str(root_attrs.get("gen_ai.request.model") or "")
        if not model_name:
            for s in dedup:
                m = (s.get("attributes") or {}).get("gen_ai.request.model")
                if m:
                    model_name = str(m)
                    break

        summaries.append(
            {
                "trace_id": tid,
                "start_ns": min_start,
                "started_at": _ns_to_iso_utc(min_start),
                "root_name": str(root_span.get("name", "")),
                "duration_ms": round(max(0, max_end - min_start) / 1e6, 2),
                "span_count": len(dedup),
                "llm_calls": sum(1 for s in dedup if _is_llm_span(s)),
                "tool_calls": sum(1 for s in dedup if _is_tool_span(s)),
                "input_tokens": sum(_int_attr(s.get("attributes") or {}, "gen_ai.usage.input_tokens") for s in dedup),
                "output_tokens": sum(_int_attr(s.get("attributes") or {}, "gen_ai.usage.output_tokens") for s in dedup),
                "error_count": sum(1 for s in dedup if _has_error(s)),
                "user_role": str(root_attrs.get("supply_chain.user_role") or ""),
                "user_prompt": str(root_attrs.get("supply_chain.user_prompt") or ""),
                "final_status": str(root_attrs.get("supply_chain.final_status") or root_span.get("status_code", "")),
                "model_name": model_name,
            }
        )

    summaries.sort(key=lambda x: x["start_ns"], reverse=True)
    return summaries[:limit]


def clear_trace_log(trace_file: Path = DEFAULT_TRACE_FILE) -> None:
    """Truncate the persisted JSONL trace file and clear the in-memory ring buffer."""
    path = Path(trace_file)
    if path.exists():
        path.write_text("", encoding="utf-8")
    if _EXPORTER_INSTANCE is not None:
        _EXPORTER_INSTANCE.clear_buffer()
