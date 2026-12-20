"""Protocol v2 driver for the local Cargo routing executable."""

import os
from pathlib import Path

from ..adapters import resolve_contract_v2
from ..waivers import effective_contract
from ..protocol import EngineCapabilities, RoutingEngineV2, RoutingOutputV2, RoutingRequestV2, SubprocessEngineV2
from .reference_router import ReferenceRoutingEngineV2

_TARGET = Path(os.environ.get("CARGO_TARGET_DIR", Path(__file__).resolve().parents[3] / "rust/coopt-router-rs/target"))


def find_rust_router() -> Path | None:
    filename = "coopt-router-rs.exe" if os.name == "nt" else "coopt-router-rs"
    for profile in ("release", "debug"):
        path = _TARGET / profile / filename
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


class RustRoutingEngineV2(RoutingEngineV2):
    def __init__(self, binary: str | Path | None = None, *, timeout: float = 60.0):
        path = Path(binary) if binary is not None else find_rust_router()
        if path is None or not path.is_file():
            raise FileNotFoundError(
                "Rust router unavailable. Run cargo build --release --offline in nextgen_engine/rust/coopt-router-rs"
            )
        self.binary = path.resolve()
        self.transport = SubprocessEngineV2([self.binary], timeout=timeout)

    def describe(self) -> EngineCapabilities:
        return self.transport.describe()

    def route(self, request: RoutingRequestV2) -> RoutingOutputV2:
        # Share the reference engine's resolution of legacy chains and untyped power pins.
        contract, _ = resolve_contract_v2(request.board, request.contract)
        contract = effective_contract(request.board, contract)
        timeout = max(self.transport.timeout, (request.time_budget_s or 0.0) + 30.0)
        return self.transport.route(request.model_copy(update={"contract": contract}), timeout=timeout)


def resolve_routing_engine(name: str = "auto") -> RoutingEngineV2:
    if name == "reference":
        return ReferenceRoutingEngineV2()
    if name == "rust":
        return RustRoutingEngineV2()
    if name == "auto":
        # Both drivers negotiate the actual request before starting search.
        # In particular, an unavailable Rust binary cannot bypass semantic checks.
        path = find_rust_router()
        return RustRoutingEngineV2(path) if path is not None else ReferenceRoutingEngineV2()
    raise ValueError(f"Unknown router {name!r}")
