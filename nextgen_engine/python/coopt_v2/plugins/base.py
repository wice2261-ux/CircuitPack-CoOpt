"""Base abstractions and registry for independent CoOpt-v2 physics analysis plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from threading import RLock
from typing import Any, Literal

from pydantic import Field

from .._geometry import pad_center_world
from ..protocol.base import ProtocolModel
from ..protocol.board import BoardIRv2, ComponentV2, TrackV2, ViaV2
from ..protocol.constraints import Contractv2
from ..protocol.spi import ComponentPoseV2

PluginEvidenceLevel = Literal[
    "EXACT_GEOMETRY",
    "ELECTRICAL_CONNECTIVITY",
    "HEURISTIC_ESTIMATE",
    "MODEL_BASED_ESTIMATE",
    "EXTERNAL_SIMULATION",
    "UNVERIFIED",
]


class PluginResult(ProtocolModel):
    """Structured result emitted by an analysis plugin with explicit evidence grading."""

    plugin_name: str
    plugin_version: str = "1.0"
    domain: str
    evidence_level: PluginEvidenceLevel
    passed: bool | None = None
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    items: list[dict[str, Any]] = Field(default_factory=list)


class AnalysisPlugin(ABC):
    """Abstract base class for isolated physics / geometry analysis plugins."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin identifier."""

    @property
    @abstractmethod
    def domain(self) -> str:
        """Engineering analysis domain (e.g. impedance, pdn, thermal, rf, assembly_3d)."""

    @property
    def version(self) -> str:
        return "1.0"

    @property
    @abstractmethod
    def evidence_level(self) -> PluginEvidenceLevel:
        """Default evidence level produced when all mandatory inputs are available."""

    @abstractmethod
    def analyze(
        self,
        board: BoardIRv2,
        *,
        contract: Contractv2 | None = None,
        placement: Any | None = None,
        routing: Any | None = None,
        **options: Any,
    ) -> PluginResult:
        """Run analysis against board state without mutating caller inputs."""


class PluginRegistry:
    """Thread-safe registry for built-in and external simulation analysis plugins."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._plugins: dict[str, AnalysisPlugin] = {}

    def register(self, plugin: AnalysisPlugin, *, replace: bool = False) -> None:
        with self._lock:
            if plugin.name in self._plugins and not replace:
                raise ValueError(f"Plugin {plugin.name!r} is already registered (pass replace=True to override)")
            self._plugins[plugin.name] = plugin

    def unregister(self, name: str) -> AnalysisPlugin | None:
        with self._lock:
            return self._plugins.pop(name, None)

    def get(self, name: str) -> AnalysisPlugin | None:
        with self._lock:
            return self._plugins.get(name)

    def for_domain(self, domain: str) -> list[AnalysisPlugin]:
        with self._lock:
            return [plugin for plugin in self._plugins.values() if plugin.domain == domain]

    def list_plugins(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": plugin.name,
                    "domain": plugin.domain,
                    "version": plugin.version,
                    "evidence_level": plugin.evidence_level,
                    "class_name": type(plugin).__name__,
                }
                for plugin in self._plugins.values()
            ]


# ---------------------------------------------------------------------------
# Shared read-only board extraction helpers used across built-in plugins.
# ---------------------------------------------------------------------------

def comp_lookup(components: list[ComponentV2]) -> tuple[dict[str, ComponentV2], dict[str, ComponentV2]]:
    by_id = {c.id: c for c in components}
    by_ref: dict[str, ComponentV2] = {}
    for comp in components:
        by_ref[comp.id] = comp
        if comp.designator and comp.designator not in by_ref:
            by_ref[comp.designator] = comp
    return by_id, by_ref


def pose_map(board: BoardIRv2, placement: Any | None) -> dict[str, ComponentPoseV2]:
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    if placement is not None:
        for pose in getattr(placement, "poses", ()):
            poses[pose.comp_id] = pose
    return poses


def tracks_and_vias(board: BoardIRv2, routing: Any | None) -> tuple[list[TrackV2], list[ViaV2]]:
    if routing is None:
        return list(board.tracks), list(board.vias)
    inner = getattr(routing, "result", routing)
    return list(getattr(inner, "tracks", ())), list(getattr(inner, "vias", ()))


def pad_world_xy(pad, pose: ComponentPoseV2) -> tuple[float, float]:
    pt = pad_center_world(pad, pose)
    return (float(pt.x), float(pt.y))


_DEFAULT_REGISTRY: PluginRegistry | None = None
_DEFAULT_LOCK = RLock()


def create_default_registry() -> PluginRegistry:
    """Create a fresh registry populated with the 5 built-in physics plugins."""
    from .impedance import ImpedancePlugin
    from .pdn import PdnPlugin
    from .rf import RfPlugin
    from .step3d import Step3DPlugin
    from .thermal import ThermalPlugin

    registry = PluginRegistry()
    for plugin in (ImpedancePlugin(), PdnPlugin(), ThermalPlugin(), RfPlugin(), Step3DPlugin()):
        registry.register(plugin)
    return registry


def default_registry() -> PluginRegistry:
    """Return the shared default registry (allows registering external plugins)."""
    global _DEFAULT_REGISTRY
    with _DEFAULT_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = create_default_registry()
        return _DEFAULT_REGISTRY
