"""Inspect and audit an EasyEDA board from the command line."""

import argparse
import json
import sys
from pathlib import Path

from .adapters import load_board_v2, resolve_contract_v2
from .eval import audit_board_v2
from .protocol import SubprocessEngineError
from .protocol.rules import dedicated_plane_layers


def _inspect(board, contract, ambiguities):
    print(f"{board.project_name} | copper layers {', '.join(map(str, board.active_copper_layers))}")
    print(f"{len(board.components)} components, {len(board.tracks)} tracks, {len(board.vias)} vias")
    planes = dedicated_plane_layers(board, contract)
    if planes:
        print("Plane nets " + ", ".join(f"L{layer}={net}" for layer, nets in sorted(planes.items()) for net in sorted(nets)))
    for region in board.geometry_regions:
        precision = "exact" if region.exact else f"curve tolerance {region.approximation_tol_mm:g} mm"
        layers = ",".join(map(str, region.layer_ids)) or "all"
        print(f"  {region.kind} {region.region_id} | layers {layers} | {len(region.outer_ring_mm) - 1} vertices, "
              f"{len(region.holes_mm)} holes | {precision}")
    print(f"{len(contract.endpoint_refs)} resolved endpoints")
    for endpoint in contract.endpoint_refs:
        print(f"  {endpoint.designator}.{endpoint.pad_number} [{endpoint.pad_id}] {endpoint.net} {endpoint.role}")
    print(f"{len(ambiguities)} endpoint resolution diagnostics")
    for warning in ambiguities:
        print(f"  {warning}")


def _summary(report):
    print(report.project_name)
    print(f"Tier 0  pin-net invariant {'yes' if report.pin_net_invariant else 'no'} | "
          f"overlap {len(report.overlap_pairs)} | components outside {len(report.out_of_board_comps)} | "
          f"component keepout {len(report.component_keepout_violations)} | "
          f"copper keepout {len(report.copper_keepout_violations)} | "
          f"copper clearance {len(report.copper_clearance_violations)} | "
          f"copper outside {len(report.copper_out_of_board_violations)} | inactive copper {len(report.invalid_copper_layers)} | "
          f"fixed {len(report.fixed_comp_violations)} | locked copper {len(report.locked_copper_violations)}")
    print(f"Tier 1  endpoints {report.connected_endpoints}/{report.total_endpoints} "
          f"({report.endpoint_connectivity_ratio:.2%}) | nets fully routed {report.net_routed_ratio:.2%} | "
          f"layer {len(report.layer_policy_violations)} | edge {len(report.board_edge_violations)} | "
          f"rigid {len(report.rigid_drift_violations)} | "
          f"decoupling geometry {sum(item.geom_pass for item in report.decoupling_reports)}/{len(report.decoupling_reports)} | "
          f"decoupling routed {sum(item.routed_pass for item in report.decoupling_reports)}/{len(report.decoupling_reports)} | "
          f"diff pairs {len(report.diff_pair_reports)} | endpoint diagnostics {len(report.ambiguities)}")
    print(f"Tier 2  track length {report.total_track_length_mm:.3f} mm | vias {report.via_count} | "
          f"bottom components {report.bottom_component_count} | template mean drift {report.template_mean_drift_mm:.6f} mm")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="coopt-v2", description="Inspect and audit EasyEDA Pro PCB geometry")
    commands = parser.add_subparsers(dest="command", required=True)
    ablate = commands.add_parser("ablate-agent", help="compare advisor policies under equal trial budgets")
    ablate.add_argument("--router", choices=("auto", "rust", "reference"), default="auto")
    ablate.add_argument("--out-dir", type=Path)
    ablate.add_argument("--json", action="store_true")
    for name, help_text in (("inspect-v2", "inspect the board and resolved constraints"),
                            ("audit", "audit existing placement and routing"),
                            ("place-benchmark", "solve and audit a CP-SAT placement"),
                            ("run", "co-optimize and audit all board nets"),
                            ("slice-benchmark", "compare three placement and routing arms on BoardC")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("project", type=Path, help=".eprj3 project or .epcb2 PCB")
        command.add_argument("--json", action="store_true", help="print the complete report as JSON")
        if name == "audit":
            command.add_argument("--contract", type=Path, help="use a legacy or v2 JSON constraint contract")
        if name in ("place-benchmark", "slice-benchmark", "run"):
            command.add_argument("--out-dir", type=Path, help="write the PCB and audit diagnostics")
            command.add_argument("--validate", action="store_true", help="validate the PCB with lceda-pro")
        if name in ("slice-benchmark", "run"):
            command.add_argument("--router", choices=("auto", "rust", "reference"), default="auto")
        if name in ("place-benchmark", "run"):
            command.add_argument("--mode", choices=("optimize", "fresh"), default="optimize")
        if name == "run":
            command.add_argument("--advisor", choices=("off", "rule", "api"), default="off")
            command.add_argument("--intent", action="append", default=[], metavar="TEXT")
            command.add_argument("--emit-html", action="store_true", help="save report HTML and JSON payload")
            command.add_argument("--placer", choices=("cpsat", "port_channel", "hpwl"), default="cpsat")
            command.add_argument("--rounds", type=int, default=3)
            command.add_argument("--time-budget", type=float, default=30.0, metavar="SECONDS")
        if name == "place-benchmark":
            command.add_argument("--scramble", action="store_true", help="overlap movable blocks before a fresh solve")
        if name == "slice-benchmark":
            command.add_argument("--placer", choices=("port-channel", "cpsat"), default="port-channel")
            command.add_argument("--perturbed", action="store_true", help="start each arm from the stressed placement")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.command == "ablate-agent":
            from .eval.ablation import format_agent_ablation, run_agent_ablation

            report = run_agent_ablation(router=args.router, out_dir=args.out_dir)
            print(json.dumps(report, indent=2) if args.json else format_agent_ablation(report))
            return 0
        if args.command == "run":
            from .eval.full_benchmark import format_full_benchmark, run_full_benchmark

            report = run_full_benchmark(args.project, placer=args.placer, router=args.router, mode=args.mode,
                                        rounds=args.rounds, time_budget_s=args.time_budget,
                                        advisor=args.advisor, intents=args.intent, emit_html=args.emit_html,
                                        out_dir=args.out_dir, validate=args.validate)
            print(json.dumps(report, indent=2) if args.json else format_full_benchmark(report))
            return int(args.validate and report.get("validation", {}).get("error") != 0)
        if args.command == "place-benchmark":
            from .eval.place_benchmark import format_place_benchmark, run_place_benchmark

            report = run_place_benchmark(args.project, mode=args.mode, scramble=args.scramble,
                                         out_dir=args.out_dir, validate=args.validate)
            print(json.dumps(report, indent=2) if args.json else format_place_benchmark(report))
            return int(args.validate and report.get("validation", {}).get("error") != 0)
        if args.command == "slice-benchmark":
            from .eval.slice_benchmark import format_slice_benchmark, run_slice_benchmark

            report = run_slice_benchmark(args.project, perturbed=args.perturbed, out_dir=args.out_dir,
                                         validate=args.validate, placer=args.placer, router=args.router)
            print(json.dumps(report, indent=2) if args.json else format_slice_benchmark(report))
            return int(args.validate and ("validation" not in report or report["validation"]["error"] != 0))
        board = load_board_v2(args.project)
        path = getattr(args, "contract", None)
        raw = json.loads(path.read_text(encoding="utf-8-sig")) if path else None
        contract, ambiguities = resolve_contract_v2(board, raw)
        if args.command == "inspect-v2":
            if args.json:
                print(json.dumps(dict(board=board.model_dump(mode="json"), contract=contract.model_dump(mode="json"),
                                      ambiguities=ambiguities), ensure_ascii=False, indent=2))
            else:
                _inspect(board, contract, ambiguities)
        else:
            report = audit_board_v2(board, contract=contract)
            if args.json:
                print(report.model_dump_json(indent=2))
            else:
                _summary(report)
    except (OSError, ValueError, SubprocessEngineError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
