"""Prometheus metrics instrumentation."""

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

HTTP_REQUESTS_TOTAL = Counter(
    "roadsafe_http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)

HTTP_REQUEST_DURATION = Histogram(
    "roadsafe_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)

TRAINING_JOBS_TOTAL = Counter(
    "roadsafe_training_jobs_total",
    "Total ML training jobs",
    ["model_type", "status"],
)

ACTIVE_TRAINING_JOBS = Gauge(
    "roadsafe_active_training_jobs",
    "Currently running training jobs",
)

PREDICTIONS_TOTAL = Counter(
    "roadsafe_predictions_total",
    "Total predictions served",
    ["kind"],
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
