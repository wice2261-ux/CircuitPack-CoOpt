"""Open Python and subprocess interfaces for placement and routing engines."""

import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import (
    ComponentPose,
    PlacementPlan,
    PlacementRequest,
    RoutingFeedback,
    RoutingOutput,
    RoutingRequest,
    RoutingResult,
)


class PlacementEngine(ABC):
    name: str

    @abstractmethod
    def place(self, request: PlacementRequest) -> PlacementPlan:
        """Return component poses for this placement iteration."""


class RoutingEngine(ABC):
    name: str

    @abstractmethod
    def route(self, request: RoutingRequest) -> RoutingOutput:
        """Return routing geometry and feedback for this iteration."""


class EngineError(RuntimeError):
    """A subprocess engine failed to run or returned an invalid response."""


ResponseT = TypeVar("ResponseT", bound=BaseModel)
EngineT = TypeVar("EngineT", PlacementEngine, RoutingEngine)


class _SubprocessEngine:
    def __init__(self, cmd: list[str], timeout: float = 60.0, *, name: str | None = None):
        if not cmd or not cmd[0]:
            raise ValueError("Engine command is empty")
        if timeout <= 0:
            raise ValueError("Engine timeout must be positive")
        self.cmd = list(cmd)
        self.timeout = timeout
        self.name = name or Path(cmd[0]).stem

    def _run(self, request: BaseModel, response_type: type[ResponseT]) -> ResponseT:
        file_input = any("{input}" in arg for arg in self.cmd)
        file_output = any("{output}" in arg for arg in self.cmd)
        directory = TemporaryDirectory(prefix="cpco-engine-") if file_input or file_output else nullcontext()
        try:
            with directory as folder:
                cmd = self.cmd
                data = request.model_dump_json()
                if folder is not None:
                    input_path = Path(folder) / "input.json"
                    output_path = Path(folder) / "output.json"
                    cmd = [
                        arg.replace("{input}", str(input_path)).replace("{output}", str(output_path))
                        for arg in cmd
                    ]
                    if file_input:
                        input_path.write_text(data, encoding="utf-8")

                completed = subprocess.run(
                    cmd, input=b"" if file_input else data.encode("utf-8"),
                    capture_output=True, timeout=self.timeout,
                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                )
                if completed.returncode:
                    stderr = (completed.stderr or b"").decode("utf-8", errors="replace").strip()
                    stdout = (completed.stdout or b"").decode("utf-8", errors="replace").strip()
                    detail = (stderr or stdout)[:1000]
                    raise EngineError(
                        f"Engine {self.name} exited with code {completed.returncode}: {detail}"
                    )
                output = output_path.read_bytes() if file_output else (completed.stdout or b"").decode("utf-8")
                return response_type.model_validate_json(output)
        except subprocess.TimeoutExpired as exc:
            raise EngineError(f"Engine {self.name} timed out after {self.timeout:g}s") from exc
        except ValidationError as exc:
            raise EngineError(f"Engine {self.name} returned invalid {response_type.__name__}: {exc}") from exc
        except (OSError, UnicodeError) as exc:
            raise EngineError(f"Could not exchange JSON with engine {self.name}: {exc}") from exc


class SubprocessPlacementEngine(_SubprocessEngine, PlacementEngine):
    def place(self, request: PlacementRequest) -> PlacementPlan:
        return self._run(request, PlacementPlan)


class SubprocessRoutingEngine(_SubprocessEngine, RoutingEngine):
    def route(self, request: RoutingRequest) -> RoutingOutput:
        return self._run(request, RoutingOutput)


def _load_engine(spec: str, base: type[EngineT], bridge: type[EngineT]) -> EngineT:
    if spec.startswith("cmd:"):
        return bridge(shlex.split(spec[4:]))
    module_name, sep, class_name = spec.partition(":")
    if not sep or not module_name or not class_name:
        raise ValueError("Engine spec must be module.path:ClassName or cmd:<command>")
    try:
        plugin = getattr(import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot load engine {spec!r}: {exc}") from exc
    if not isinstance(plugin, type) or not issubclass(plugin, base):
        raise ValueError(f"Engine {spec!r} must be a {base.__name__} subclass")
    try:
        return plugin()
    except TypeError as exc:
        raise ValueError(f"Cannot instantiate engine {spec!r}: {exc}") from exc


def load_placement_engine(spec: str) -> PlacementEngine:
    if spec in ("builtin", "default", "coopt_v2", "cpsat"):
        spec = "cpco.engines.coopt_v2_bridge:CoOptV2PlacementEngine"
    elif spec in ("minimal", "mvp"):
        spec = "cpco.engines.placer:MinimalPlacementEngine"
    elif spec == "identity":
        return IdentityPlacementEngine()
    return _load_engine(spec, PlacementEngine, SubprocessPlacementEngine)


def load_routing_engine(spec: str) -> RoutingEngine:
    if spec in ("builtin", "default", "coopt_v2", "rust"):
        spec = "cpco.engines.coopt_v2_bridge:CoOptV2RoutingEngine"
    elif spec in ("minimal", "mvp"):
        spec = "cpco.engines.router:MinimalRoutingEngine"
    elif spec == "passthrough":
        return PassthroughRoutingEngine()
    elif spec == "freerouting":
        spec = "plugins_examples.freerouting_spi_router:FreeRoutingSPIEngine"
    return _load_engine(spec, RoutingEngine, SubprocessRoutingEngine)


class IdentityPlacementEngine(PlacementEngine):
    name = "identity"

    def place(self, request: PlacementRequest) -> PlacementPlan:
        return PlacementPlan(
            engine_name=self.name, iteration=request.iteration,
            poses=[
                ComponentPose(
                    comp_id=comp.id, designator=comp.designator, x_mm=comp.x_mm,
                    y_mm=comp.y_mm, angle_deg=comp.angle_deg, layer=comp.layer,
                )
                for comp in request.board.components
            ],
        )


class PassthroughRoutingEngine(RoutingEngine):
    name = "passthrough"

    def route(self, request: RoutingRequest) -> RoutingOutput:
        return RoutingOutput(
            result=RoutingResult(
                engine_name=self.name, tracks=request.board.tracks, vias=request.board.vias,
            ),
            feedback=RoutingFeedback(
                iteration=request.iteration, notes=["Existing routes passed through without analysis."],
            ),
        )
