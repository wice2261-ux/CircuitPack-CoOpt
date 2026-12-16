"""Built-in placement and routing engines (CoOpt-v2 default, minimal MVP legacy)."""

from importlib import import_module

__all__ = [
    "CoOptV2PlacementEngine",
    "CoOptV2RoutingEngine",
    "MinimalPlacementEngine",
    "MinimalRoutingEngine",
]


def __getattr__(name: str):
    # Keep legacy engines and geometry helpers independent of the v2 solver imports.
    if name not in __all__:
        raise AttributeError(name)
    module = {"MinimalPlacementEngine": ".placer", "MinimalRoutingEngine": ".router"}.get(
        name, ".coopt_v2_bridge"
    )
    return getattr(import_module(module, __name__), name)
