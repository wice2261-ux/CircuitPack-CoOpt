"""Controlled placement–routing comparison on the real BoardC layout."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from cpco.eprj3.cli_bridge import LcedaCli, LcedaCliError

from .._geometry import pad_center_world
from ..adapters import load_board_v2, resolve_contract_v2, writeback_v2
from ..adapters.eprj3_v2 import resolve_project_files
from ..orchestrator.coopt_v2 import CoOptResult, CounterfactualOrchestratorV2, route_and_audit
from ..planner.placement import HPWLOnlyPlacerV2, PlacementScorer, PortChannelPlacerV2, rotate_component, translate
from ..planner.topology import evaluate_port_inversions, rotate_rigid_group
from ..protocol import (
    BoardIRv2, ComponentPoseV2, Contractv2, DecouplingV2Constraint, DiffPairStageRef, DiffPairV2Constraint,
    ModuleGroupV2, NetClassV2, PlacementPlanV2, PlacementRequestV2, SpatialLockV2, TypedEndpointRef,
    assert_capabilities_compatible,
)
from ..router.reference_router import ReferenceRoutingEngineV2
from .auditor import audit_board_v2

SLICE_NETS = ("USB_DP", "USB_DM", "SPI1_SCK", "SPI1_MOSI", "SPI1_MISO", "3V3_SENS", "3V3_MCU")
ARM_NAMES = ("existing_placement + v2_router", "hpwl_only_placer + v2_router", "coopt_v2_counterfactual")
ARM_BUDGET_S = 90.0


@dataclass
class BoardCSlice:
    board: BoardIRv2
    contract: Contractv2
    placement: PlacementPlanV2
    target_nets: tuple[str, ...]
    target_endpoints: list[TypedEndpointRef]


def build_boardc_vertical_slice(project, *, perturbed=False) -> BoardCSlice:
    """Keep physical obstacles and pin identities while resetting the saved routing artwork."""
    board = project if isinstance(project, BoardIRv2) else load_board_v2(project)
    components = {comp.designator: comp for comp in board.components}
    if not set(SLICE_NETS) <= {pad.net for comp in components.values() for pad in comp.pads} or not any(
        r.kind == "keepout" and "COPPER" in r.prohibit_types for r in board.geometry_regions
    ):
        raise ValueError("Expected BoardC's USB, SPI and power nets and PROHIBIT keepout")
    board = board.model_copy(update={
        "tracks": [t for t in board.tracks if t.locked],
        "vias": [v for v in board.vias if v.locked],
        "geometry_regions": [r for r in board.geometry_regions
                             if r.kind != "copper_zone" or r.locked or not r.is_filled],
    })
    required = {"USB1", "D1", "U9", "U1", "U6", "U7", "U8", "R1"}
    if not required <= components.keys():
        raise ValueError(f"Missing BoardC slice components: {sorted(required - components.keys())}")

    def endpoint(ref, pin, net, role):
        comp = components[ref]
        matches = [pad for pad in comp.pads if pad.pad_number == pin and pad.net == net]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one BoardC pad {ref}.{pin} on {net}")
        return TypedEndpointRef(comp_id=comp.id, designator=ref, pad_number=pin, pad_id=matches[0].pad_id,
                                net=net, role=role)

    stages = []
    stage_pins = (
        ("USB1", (("A6", "pos", "out"), ("B7", "neg", "out"))),
        ("D1", (("6", "pos", "in"), ("4", "neg", "in"), ("1", "pos", "out"), ("3", "neg", "out"))),
        ("U9", (("5", "pos", "in"), ("6", "neg", "in"))),
    )
    for ref, pins in stage_pins:
        stages.append(DiffPairStageRef(comp_id=components[ref].id, designator=ref, endpoint_refs=[
            endpoint(ref, pin, "USB_DP" if polarity == "pos" else "USB_DM", f"diff_{polarity}_{direction}")
            for pin, polarity, direction in pins
        ]))
    pair = DiffPairV2Constraint(name="DP1", positive_net="USB_DP", negative_net="USB_DM",
                               flow_chain=[stage.designator for stage in stages], stages=stages,
                               endpoint_refs=[endpoint("USB1", "B6", "USB_DP", "generic"),
                                              endpoint("USB1", "A7", "USB_DM", "generic")],
                               width_mm=0.15, gap_mm=0.15, max_vias=2)
    cap_specs = (("C1", "U1"), ("C2", "U1"), ("C11", "U6"), ("C12", "U6"),
                 ("C16", "U7"), ("C17", "U7"), ("C18", "U8"), ("C19", "U8"), ("C22", "U9"))
    decoupling = []
    for cap_ref, target_ref in cap_specs:
        cap, chip = components[cap_ref], components[target_ref]
        net = "3V3_MCU" if target_ref == "U9" else "3V3_SENS"
        cap_pad, = [pad for pad in cap.pads if pad.net == net]
        origin = pad_center_world(cap_pad, ComponentPoseV2.from_component(cap))
        target_pad = min((pad for pad in chip.pads if pad.net == net),
                         key=lambda pad: pad_center_world(pad, ComponentPoseV2.from_component(chip)).distance(origin))
        distance = origin.distance(pad_center_world(target_pad, ComponentPoseV2.from_component(chip)))
        # Use the nominal fixture placement plus routing and placement tolerance for both arms.
        limit = max(2.5, round(distance + 0.5, 2))
        decoupling.append(DecouplingV2Constraint(
            cap_ref=cap_ref, target_ic=target_ref, target_pin=target_pad.pad_number, power_net=net,
            cap_endpoint=endpoint(cap_ref, cap_pad.pad_number, net, "decoupling_cap_pwr"),
            target_endpoint=endpoint(target_ref, target_pad.pad_number, net, "ic_power_pin"),
            max_dist_mm=limit, max_routed_len_mm=limit + 1.0,
        ))

    modules = []
    for anchor, cap_a, cap_b, resistor in (("U1", "C1", "C2", "R3"), ("U6", "C11", "C12", "R5"),
                                           ("U7", "C16", "C17", "R6"), ("U8", "C18", "C19", "R8")):
        a = components[anchor]
        members = [anchor, cap_a, cap_b, resistor]
        modules.append(ModuleGroupV2(
            pack_id=f"imu-{anchor}", anchor_ref=anchor, members=members, core_locked_members=[anchor],
            template_offsets_mm={ref: (components[ref].x_mm - a.x_mm, components[ref].y_mm - a.y_mm,
                                       (components[ref].angle_deg - a.angle_deg) % 360) for ref in members},
        ))
    movable = {"D1", "R1", "C22", *(ref for group in modules for ref in group.members)}
    contract, ambiguities = resolve_contract_v2(board, Contractv2(
        name="BoardC vertical slice", diff_pairs=[pair], decoupling=decoupling, module_groups=modules,
        spatial_locks=[
            SpatialLockV2(comp_ref="USB1", lock_type="board_edge", edge="BOTTOM", allow_courtyard_overhang=True),
            *(SpatialLockV2(comp_ref=ref, lock_type="fixed") for ref in sorted(components.keys() - movable - {"USB1"})),
        ],
        net_classes=[NetClassV2(name="IMU land-pattern escape", nets=list(SLICE_NETS[2:]), width_mm=0.15,
                                clearance_mm=0.12)],
    ))
    if ambiguities:
        raise ValueError(f"Ambiguous BoardC endpoints: {ambiguities}")
    targets = [end for cap in contract.decoupling for end in (cap.cap_endpoint, cap.target_endpoint)]
    placement = PlacementPlanV2.from_board(board)
    if perturbed:
        scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract, target_nets=list(SLICE_NETS),
                                                    target_endpoints=targets))
        placement = rotate_component(placement, components["D1"].id, 180)
        group = next(group for group in modules if group.anchor_ref == "U1")
        imu = rotate_rigid_group(board, placement, group, 180)
        members = {components[ref].id for ref in group.members}
        for dx, dy in ((4.0, -1.25), (4.0, -0.5), (5.0, -1.25), (5.0, 0.0), (0.0, 0.0)):
            candidate = translate(imu, members, dx, dy)
            if scorer.legal(candidate):
                placement = candidate
                break
        blocker = components["R1"]
        for x, y in ((37.5, 9.0), (38.0, 9.0), (36.0, 13.5)):
            candidate = translate(placement, {blocker.id}, x - blocker.x_mm, y - blocker.y_mm)
            if scorer.legal(candidate):
                placement = candidate
                break
        if not scorer.legal(placement):
            raise ValueError("The BoardC perturbation violates placement constraints")
    return BoardCSlice(board, contract, placement, SLICE_NETS, targets)


def _metrics(result, elapsed, inversions):
    report = result.audit
    return dict(
        tier0=report.lexicographic_key()[0], tier1=report.lexicographic_key()[1],
        pin_net_invariant=report.pin_net_invariant, connected_endpoints=report.connected_endpoints,
        total_endpoints=report.total_endpoints, usb=[item.model_dump() for item in report.diff_pair_reports],
        decoupling=[item.model_dump() for item in report.decoupling_reports],
        track_length_mm=report.total_track_length_mm, vias=report.via_count,
        port_inversions=inversions.inversions, elapsed_ms=round(elapsed * 1000),
        score=report.lexicographic_key(),
    )


def run_slice_benchmark(project, *, perturbed=False, out_dir=None, validate=False, time_budget_s=ARM_BUDGET_S):
    if time_budget_s <= 0:
        raise ValueError("Benchmark requires a positive per-arm budget")
    scenario = build_boardc_vertical_slice(project, perturbed=perturbed)
    board, contract, start = scenario.board, scenario.contract, scenario.placement
    nets, endpoints = list(scenario.target_nets), scenario.target_endpoints
    router, hpwl = ReferenceRoutingEngineV2(), HPWLOnlyPlacerV2()
    assert_capabilities_compatible(router.describe(), board, contract)
    assert_capabilities_compatible(hpwl.describe(), board, contract)
    results, elapsed = [], []
    for name in ARM_NAMES:
        started = monotonic()
        if name == "coopt_v2_counterfactual":
            # The identical starting route is deterministic and shared by the two arms.
            base = results[0]
            result = CounterfactualOrchestratorV2(router, PortChannelPlacerV2()).run(
                board, contract, start, target_nets=nets, target_endpoints=endpoints,
                time_budget_s=max(0.001, time_budget_s - elapsed[0]),
                initial_routing=base.routing.model_copy(deep=True), initial_audit=base.audit,
            )
            duration = monotonic() - started + elapsed[0]
        else:
            placement = hpwl.place(PlacementRequestV2(
                board=board, contract=contract, previous_placement=start, target_nets=nets, target_endpoints=endpoints,
            )) if name == ARM_NAMES[1] else start
            routing, audit = route_and_audit(router, board, contract, placement, nets, endpoints,
                                             time_budget_s=min(time_budget_s / 3, max(
                                                 0.001, time_budget_s - (monotonic() - started))))
            result, duration = CoOptResult(placement, routing, audit), monotonic() - started
        results.append(result)
        elapsed.append(duration)
    winner = min(range(len(results)), key=lambda index: results[index].audit.lexicographic_key())
    report = dict(
        project=board.project_name, perturbed=perturbed, time_budget_s=time_budget_s, target_nets=nets,
        endpoint_resolution_ambiguities=contract.ambiguities, winner=ARM_NAMES[winner],
        arms={name: _metrics(result, duration, evaluate_port_inversions(
            board, result.placement, contract, nets, target_endpoints=endpoints,
        )) for name, result, duration in zip(ARM_NAMES, results, elapsed)},
        counterfactual_trials=results[-1].trials,
    )
    if out_dir is not None or validate:
        out_dir = Path(out_dir or "work_temp/coopt-v2/p2_slice_out")
        out_dir.mkdir(parents=True, exist_ok=True)
        project = Path(project)
        source = resolve_project_files(project)["pcb_path"] if project.suffix.lower() == ".eprj3" else project
        winning = results[winner]
        output = writeback_v2(source, winning.placement, winning.routing.result, out_dir / "winner.epcb2",
                              clear_unlocked_fills=True)
        reloaded = load_board_v2(output)
        serialized = audit_board_v2(reloaded, contract=contract, baseline_board=board,
                                     target_nets=nets, target_endpoints=endpoints,
                                     rigid_edge_unlocks=winning.rigid_edge_unlocks)
        if serialized.lexicographic_key()[:4] != winning.audit.lexicographic_key()[:4]:
            raise ValueError("Serialized PCB changed the audited hard constraints or connectivity")
        report["written_pcb"] = str(output)
        if validate:
            try:
                validation = LcedaCli().validate_file(output, lenient=True)
            except LcedaCliError as exc:
                report["validation_error"] = str(exc)
            else:
                report["validation"] = validation["summary"]
                (out_dir / "lceda-validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        for index, result in enumerate(results):
            (out_dir / f"arm-{index + 1}-audit.json").write_text(result.audit.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_slice_benchmark(report):
    lines = ["| Arm | Tier 0 | Tier 1 | Pins | Endpoints | USB chain | USB vias | USB crossings | "
             "Decoupling geom/routed | Track mm | Vias | Port inversions | Elapsed ms |",
             "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in report["arms"].items():
        usb = row["usb"][0]
        items = row["decoupling"]
        geom = sum(cap["geom_pass"] for cap in items)
        routed = sum(cap["routed_pass"] for cap in items)
        lines.append(
            f"| {name} | {row['tier0']} | {row['tier1']} | {'100%' if row['pin_net_invariant'] else 'changed'} | "
            f"{row['connected_endpoints']}/{row['total_endpoints']} | {'pass' if usb['flow_chain_pass'] else 'fail'} | "
            f"{usb['via_count']} | {len(usb['polarity_crossings'])} | {geom}/{len(items)} · {routed}/{len(items)} | "
            f"{row['track_length_mm']:.3f} | {row['vias']} | {row['port_inversions']} | {row['elapsed_ms']} |"
        )
    lines.append(f"Winner {report['winner']}")
    if "validation" in report:
        summary = report["validation"]
        lines.append(f"lceda-pro format validate --lenient · {summary['error']} errors, "
                     f"{summary.get('warning', 0)} warnings")
    if "validation_error" in report:
        lines.append(f"lceda-pro validation failed · {report['validation_error']}")
    return "\n".join(lines)
