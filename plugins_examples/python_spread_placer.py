"""Customize placement while reusing the baseline's constraint legalization."""

from cpco.engines.placer import MinimalPlacementEngine
from cpco.spi import PlacementPlan, PlacementRequest


class SpreadPlacementEngine(MinimalPlacementEngine):
    """Spread congested components and pull eligible capacitors toward their target pads."""

    name = "example-spread-placer"
    _congestion_push_scale = 1.25
    _overlap_padding_mm = MinimalPlacementEngine._overlap_padding_mm + 0.4
    _pad_pull_fraction = 0.7
    _allow_rigid_member_rotation = False

    def place(self, request: PlacementRequest) -> PlacementPlan:
        plan = super().place(request)
        plan.score_breakdown.update({
            "congestion_push_scale": self._congestion_push_scale,
            "overlap_padding_mm": self._overlap_padding_mm,
            "decoupling_pad_pull_fraction": self._pad_pull_fraction,
        })
        return plan
