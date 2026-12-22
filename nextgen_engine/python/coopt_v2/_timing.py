"""Per-run wall-clock counters. Child process timings nest inside transport."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

_active = ContextVar("coopt_profile", default=None)
_FIELDS = (
    "source_load_ms", "rule_resolve_ms", "placement_ms", "request_bytes", "response_bytes",
    "python_encode_ms", "spawn_transport_ms", "rust_parse_ms", "world_build_ms",
    "routing_search_ms", "connectivity_ms", "python_decode_ms", "audit_ms",
    "writeback_reload_ms", "total_wall_ms",
)


@contextmanager
def profile_run():
    profile = dict.fromkeys(_FIELDS, 0)
    token = _active.set(profile)
    try:
        yield profile
    finally:
        _active.reset(token)


def accumulate(metrics):
    profile = _active.get()
    if profile is not None:
        for key in profile.keys() & metrics.keys():
            profile[key] += metrics[key]


@contextmanager
def measure(key):
    start = perf_counter()
    try:
        yield
    finally:
        accumulate({key: (perf_counter() - start) * 1000})

