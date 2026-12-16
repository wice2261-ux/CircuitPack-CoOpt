"""Paired advisor trials on BoardC and a top-only clock escape."""

import json
from math import hypot
from pathlib import Path
from time import monotonic

from shapely.geometry import box

from ..orchestrator.coopt_v2 import CounterfactualOrchestratorV2
from ..planner.placement import component_refs, pose_map, rotate_component
from ..protocol import (
    BoardIRv2, ComponentV2, Contractv2, GeometryRegion, LayerPolicyV2, NetV2, PadV2, PlacementPlanV2,
    PlacementRequestV2,
)
from ..router import resolve_routing_engine
from .slice_benchmark import build_boardc_vertical_slice


def build_clock_escape() -> PlacementRequestV2:
    """A via-free flex neck between two locked launch pads.

    Edge exclusions leave 0.70 mm for CLK. The 1.50 mm high R1 courtyard
    restricts its centre to y=0.75..1.25. Its length exceeds the 2 mm neck
    width, excluding quarter turns. Either 1 mm high land blocks every
    legal 0.2 mm track centreline at any longitudinal placement between
    the launches. The auxiliary resistor nets each terminate off-slice.
    """
    def launch(ref, x):
        return ComponentV2(
            id=ref, designator=ref, x_mm=x, y_mm=1, locked=True,
            courtyard_polygon_mm=list(box(-1, -0.95, 1, 0.95).exterior.coords),
            pads=[PadV2(pad_number="1", net="CLK", width_mm=0.6, height_mm=0.5)],
        )

    resistor = ComponentV2(
        id="R1", designator="R1", package="0603", x_mm=5.5, y_mm=1,
        pads=[PadV2(pad_number=str(i), net=net, rel_x_mm=x, width_mm=0.8, height_mm=1)
              for i, (net, x) in enumerate((("AUX", -0.8), ("BIAS", 0.8)), 1)],
    )
    outline = list(box(0, 0, 12, 2).exterior.coords)
    board = BoardIRv2(
        project_name="Clock escape", components=[launch("J1", 1), resistor, launch("J2", 11)],
        nets=[NetV2(name=net) for net in ("CLK", "AUX", "BIAS")],
        geometry_regions=[
            GeometryRegion(region_id="flex", kind="board_outline", outer_ring_mm=outline),
            GeometryRegion(region_id="bend", kind="keepout", prohibit_types=["VIA"], outer_ring_mm=outline),
            *(GeometryRegion(region_id=name, kind="keepout", prohibit_types=["TRACK"],
                             outer_ring_mm=list(box(0, low, 12, high).exterior.coords))
              for name, low, high in (("south", 0, 0.65), ("north", 1.35, 2))),
        ],
    )
    return PlacementRequestV2(
        board=board, contract=Contractv2(layer_policy=LayerPolicyV2(policy="top_only")),
        previous_placement=PlacementPlanV2.from_board(board), target_nets=["CLK"],
    )


def _intent_conflict():
    boards = Path(__file__).resolve().parents[4] / "benchmarks/boards"
    scenario = build_boardc_vertical_slice(boards / "BoardC_IMU_4L/BoardC_IMU_4L.eprj3")
    # Perturb only the USB protection part. This leaves the four verified
    # IMU packs at their nominal poses, with two competitive USB fixes.
    diode = component_refs(scenario.board)["D1"]
    return PlacementRequestV2(
        board=scenario.board, contract=scenario.contract,
        previous_placement=rotate_component(scenario.placement, diode, 180),
        target_nets=list(scenario.target_nets), target_endpoints=scenario.target_endpoints,
    )


def _arm(name, router, request, config, trial_budget):
    from ..advisor import TwoTierAdvisor

    board, contract, initial = request.board, request.contract, request.previous_placement
    loop = CounterfactualOrchestratorV2(router, rounds=1, candidate_limit=2)
    started = monotonic()
    result = loop.run(
        board, contract, initial, target_nets=request.target_nets, target_endpoints=request.target_endpoints,
        advisor=TwoTierAdvisor(config), trial_budget=trial_budget,
    )
    elapsed_ms = round((monotonic() - started) * 1000)
    before, after = pose_map(board, initial), pose_map(board, result.placement)
    refs = component_refs(board)
    # Measure the sum of rigid module anchor displacements and count each
    # rotated module once, independently of its number of constituents.
    anchors = [refs[g.anchor_ref] for g in contract.module_groups if g.mode == "rigid"]
    disturbance = sum(hypot(after[k].x_mm - before[k].x_mm, after[k].y_mm - before[k].y_mm) for k in anchors)
    rotated = sum((before[k].angle_deg - after[k].angle_deg) % 360 != 0 for k in anchors)
    audit = result.audit
    tier0, tier1 = audit.lexicographic_key()[:2]
    return dict(
        arm=name, advisor=config.mode, design_intents=config.design_intents, seed=request.seed,
        candidate_limit=loop.candidate_limit, trial_budget=trial_budget, target_nets=request.target_nets,
        connected_endpoints=audit.connected_endpoints, total_endpoints=audit.total_endpoints,
        endpoint_connectivity_ratio=audit.endpoint_connectivity_ratio, tier0=tier0, tier1=tier1,
        pin_net_invariant=audit.pin_net_invariant, module_disturbance_mm=round(disturbance, 6),
        rotated_modules=rotated, bottom_components=sorted(p.designator for p in after.values() if p.layer == "BOTTOM"),
        trial_count=len(result.trials), trials=result.trials, elapsed_ms=elapsed_ms,
        estimated_tokens=sum(log.tokens.total_tokens for log in result.advisor_decisions),
        advisor_decisions=[log.model_dump(mode="json") for log in result.advisor_decisions],
        equity_waivers=[w.model_dump(mode="json") for w in result.equity_waivers],
    )


def run_agent_ablation(*, router="auto", out_dir=None):
    """Compare identical shortlists and trial caps, including any waiver trial."""
    from ..advisor import AdvisorConfig

    engine = resolve_routing_engine(router)
    report = dict(router=engine.describe().engine_name)
    for key, request, names, intents, budget, level2 in (
        ("experiment_a", _intent_conflict(), ("deterministic_order", "agent_level1_rule"),
         ["retain_verified_module_layout"], 1, 0),
        ("experiment_b", build_clock_escape(), ("deterministic_only", "agent_two_tier_equity"), [], 3, 1),
    ):
        report[key] = [
            _arm(name, engine, request.model_copy(deep=True),
                 AdvisorConfig(mode=mode, design_intents=intents, max_l2_calls=level2), budget)
            for name, mode in zip(names, ("off", "rule"), strict=True)
        ]
    if out_dir is not None:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_agent_ablation(report):
    lines = [
        f"Router {report['router']}",
        "| Experiment | Arm | Endpoints | Tier 0 | Tier 1 | Module mm | Rotated | Trials/budget | Est. tokens | ms | Verified waiver |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in ("experiment_a", "experiment_b"):
        for row in report[key]:
            waivers = ", ".join(f"{w['waived_rule']} ({', '.join(w['target_refs'])})"
                                for w in row["equity_waivers"] if w["verified"])
            lines.append(
                f"| {key[-1].upper()} | {row['arm']} | {row['connected_endpoints']}/{row['total_endpoints']} | "
                f"{row['tier0']} | {row['tier1']} | {row['module_disturbance_mm']:.6f} | {row['rotated_modules']} | "
                f"{row['trial_count']}/{row['trial_budget']} | {row['estimated_tokens']} | {row['elapsed_ms']} | "
                f"{waivers or '-'} |"
            )
    return "\n".join(lines)
