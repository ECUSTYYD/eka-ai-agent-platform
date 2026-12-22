"""零依赖 Prometheus 文本指标：HTTP 请求计数/延迟直方图与少量业务计数器。

进程内聚合，适合单副本或每副本分别抓取；多副本聚合需 Prometheus 侧汇总。
"""

from __future__ import annotations

import threading
from collections import defaultdict

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape(label: str) -> str:
    return str(label).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(pairs: dict[str, str]) -> str:
    if not pairs:
        return ""
    body = ",".join(f'{key}="{_escape(value)}"' for key, value in sorted(pairs.items()))
    return "{" + body + "}"


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._request_count: dict[tuple[str, str, str], int] = defaultdict(int)
        self._latency: dict[tuple[str, str], dict] = {}
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = defaultdict(int)

    def observe_http(self, method: str, path: str, status: int, duration_seconds: float) -> None:
        key = (method.upper(), path, str(status))
        lkey = (method.upper(), path)
        with self._lock:
            self._request_count[key] += 1
            stats = self._latency.get(lkey)
            if stats is None:
                stats = {
                    "count": 0,
                    "sum": 0.0,
                    "buckets": [0] * (len(_LATENCY_BUCKETS) + 1),
                }
                self._latency[lkey] = stats
            stats["count"] += 1
            stats["sum"] += float(duration_seconds)
            for idx, bound in enumerate(_LATENCY_BUCKETS):
                if duration_seconds <= bound:
                    stats["buckets"][idx] += 1
            stats["buckets"][-1] += 1

    def inc(self, name: str, **labels: str) -> None:
        key = (name, tuple(sorted((str(k), str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] += 1

    def render(self, extra_info: dict[str, str] | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            request_items = sorted(self._request_count.items())
            latency_items = sorted(self._latency.items())
            counter_items = sorted(self._counters.items())

        lines.append("# HELP eka_http_requests_total Total HTTP requests.")
        lines.append("# TYPE eka_http_requests_total counter")
        for (method, path, status), count in request_items:
            lines.append(
                "eka_http_requests_total"
                + _labels({"method": method, "path": path, "status": status})
                + f" {count}"
            )

        lines.append("# HELP eka_http_request_duration_seconds HTTP request latency in seconds.")
        lines.append("# TYPE eka_http_request_duration_seconds histogram")
        for (method, path), stats in latency_items:
            base = {"method": method, "path": path}
            for idx, bound in enumerate(_LATENCY_BUCKETS):
                bucket_labels = {**base, "le": str(bound)}
                lines.append(
                    "eka_http_request_duration_seconds_bucket"
                    + _labels(bucket_labels)
                    + f" {stats['buckets'][idx]}"
                )
            inf_labels = {**base, "le": "+Inf"}
            lines.append(
                "eka_http_request_duration_seconds_bucket"
                + _labels(inf_labels)
                + f" {stats['buckets'][-1]}"
            )
            lines.append(
                "eka_http_request_duration_seconds_sum" + _labels(base) + f" {stats['sum']:.6f}"
            )
            lines.append(
                "eka_http_request_duration_seconds_count" + _labels(base) + f" {stats['count']}"
            )

        grouped: dict[str, list[tuple[dict[str, str], int]]] = defaultdict(list)
        for (name, label_tuple), count in counter_items:
            grouped[name].append((dict(label_tuple), count))
        for name in sorted(grouped):
            lines.append(f"# HELP {name} Application counter.")
            lines.append(f"# TYPE {name} counter")
            for labels, count in grouped[name]:
                lines.append(name + _labels(labels) + f" {count}")

        lines.append("# HELP eka_build_info Build and runtime information.")
        lines.append("# TYPE eka_build_info gauge")
        lines.append("eka_build_info" + _labels(extra_info or {}) + " 1")
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
