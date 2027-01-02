"""CircuitPack-CoOpt command line."""

import argparse
from hashlib import sha256
import json
import math
import sys
from pathlib import Path

from . import __version__
from .eprj3 import LcedaCli, LcedaCliError, load_board
from .ir import BoardIR


def _board_summary(board: BoardIR) -> dict:
    layers = {"TOP": 0, "BOTTOM": 0}
    for component in board.components:
        layers[component.layer] += 1
    return {
        "project_name": board.project_name,
        "project_path": board.project_path,
        "copper_layer_count": board.copper_layer_count,
        "component_count": len(board.components),
        "components_by_layer": layers,
        "designators_sample": sorted({c.designator for c in board.components if c.designator})[:15],
        "net_count": len(board.nets),
        "diff_pairs": [pair.model_dump() for pair in board.diff_pairs],
        "track_count": len(board.tracks),
        "via_count": len(board.vias),
        "keepout_count": len(board.keepouts),
        "schematic": board.schematic.model_dump(),
    }


def _inspect_text(data: dict) -> str:
    by_layer = data["components_by_layer"]
    schematic = data["schematic"]
    designators = ", ".join(data["designators_sample"]) or "(none)"
    pairs = ", ".join(
        f"{pair['name']} ({pair['positive_net']}, {pair['negative_net']})" for pair in data["diff_pairs"]
    ) or "(none)"
    return "\n".join([
        data["project_name"],
        f"Copper layers: {data['copper_layer_count']}",
        f"Components: {data['component_count']} ({by_layer['TOP']} top, {by_layer['BOTTOM']} bottom)",
        f"Designators: {designators}",
        f"Nets: {data['net_count']}",
        f"Differential pairs: {pairs}",
        f"Tracks: {data['track_count']}  Vias: {data['via_count']}  Keepouts: {data['keepout_count']}",
        f"Schematic: {schematic['sheet_count']} sheets, {schematic['component_count']} components, "
        f"{schematic['wire_count']} wires",
    ])


def _doctor_text(info: dict) -> str:
    if not info["available"]:
        return info.get("error") or "EasyEDA Pro CLI not found"
    doctor = info["doctor"]
    return "\n".join([
        f"EasyEDA Pro CLI {info['version'] or '(unknown version)'}",
        f"Executable: {info['executable']}",
        f"Mode: {info['mode'].get('mode', 'unknown')}",
        f"Editor bridge: {'connected' if doctor.get('connected') else 'disconnected'}",
    ])


def _validation_text(report: dict) -> str:
    stats = report["summary"]
    lines = [f"{stats['error']} errors, {stats.get('warning', 0)} warnings, {stats.get('info', 0)} info"]
    for problem in report.get("problems", []):
        location = f" line {problem['fileLine']}" if "fileLine" in problem else ""
        lines.append(
            f"{problem.get('severity', 'issue')}{location}: {problem.get('message', problem.get('code', ''))}"
        )
    return "\n".join(lines)


def _module_ids(value: str) -> list[str]:
    modules = [item.strip() for item in value.split(",")]
    if not all(modules):
        raise argparse.ArgumentTypeError("expected comma-separated pack IDs")
    return list(dict.fromkeys(modules))


def _net_mapping(value: str) -> tuple[str, str]:
    old, _, new = value.partition("=")
    if not old.strip() or not new.strip():
        raise argparse.ArgumentTypeError("expected OLD=NEW")
    return old.strip(), new.strip()


def _anchor_mm(value: str) -> tuple[float, float]:
    try:
        x, y = map(float, value.split(","))
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected two finite coordinates in millimeters (X,Y)")


def _configured_llm():
    from .llm import LLMConfig, OpenAICompatibleClient

    config = LLMConfig.from_env()
    client = OpenAICompatibleClient(config)
    return client if config.provider != "rule" and client.is_configured() else None


def _decompile_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .pack.decompiler import build_selector_payload, decompile_project
    from .viz import render_pack_selector_html

    payload = build_selector_payload(args.project_path) if args.list_only or args.emit_selector else None
    if args.list_only:
        modules = payload["modules"]
        if args.modules:
            selected = set(args.modules)
            unknown = selected - {module["pack_id"] for module in modules}
            if unknown:
                raise ValueError(f"Unknown pack IDs: {', '.join(sorted(unknown))}")
            modules = [module for module in modules if module["pack_id"] in selected]
        data = {"project_name": payload["project_name"], "modules": modules}
        lines = [f"{module['pack_id']}  {module['display_name']}" for module in modules]
    else:
        packs = decompile_project(
            args.project_path, args.out_dir, module_ids=args.modules, default_mode=args.mode,
            llm_client=_configured_llm(),
        )
        lines = [str(pack) for pack in packs]
        data = {"packs": lines.copy()}
    if args.emit_selector:
        render_pack_selector_html(payload, output_path=args.emit_selector)
        data["selector_html"] = str(args.emit_selector)
        lines.append(f"Selector: {args.emit_selector}")
    return data, "\n".join(lines)


def _install_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .pack.installer import install_pack

    report = install_pack(
        args.project_path, args.pack_dir, mode=args.mode, net_map=dict(args.net_map),
        constraints_path=args.constraints, sch_only=args.sch_only, anchor_mm=args.anchor,
    )
    lines = [
        f"Installed {report.instance_id} ({report.mode})",
        f"Schematic: {report.sch_file} ({report.inserted_sch_components} components)",
    ]
    if report.pcb_file:
        lines.append(f"PCB: {report.pcb_file} ({report.inserted_pcb_components} components)")
    lines.append(f"Constraints: {report.constraints_file}")
    lines.extend(f"Warning: {warning}" for warning in report.warnings)
    return report.model_dump(mode="json"), "\n".join(lines)


def _export_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .pack.exporter import export_open_source_bundle

    report = export_open_source_bundle(
        args.project_path, args.out_dir, selection=args.select_file, module_ids=args.modules,
        default_mode=args.mode, include_project=not args.no_include_project, emit_selector=not args.no_selector,
        llm_client=_configured_llm(),
    )
    return report.model_dump(mode="json"), "\n".join([
        f"Exported {len(report.exported_packs)} packs to {report.output_dir}",
        f"Index: {report.index_file}",
        f"Catalog: {report.catalog_file}",
    ])


def _selector_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .pack.decompiler import build_selector_payload
    from .viz import render_pack_selector_html

    payload = build_selector_payload(args.project_path)
    render_pack_selector_html(payload, output_path=args.out)
    return {"selector_html": str(args.out), "project_name": payload["project_name"]}, str(args.out)


def _write_cli_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip("\n") + "\n", encoding="utf-8")


def _compile_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .ir.constraints import ConstraintContract
    from .llm import apply_constraint_patch, build_harness_prompt, compile_constraints

    if args.emit_prompt and args.apply_json:
        raise ValueError("--emit-prompt requires --text or --text-file")
    board = load_board(args.project_path)
    base = (ConstraintContract.model_validate_json(args.base.read_text(encoding="utf-8-sig"))
            if args.base else None)
    if args.apply_json:
        patch = json.loads(args.apply_json.read_text(encoding="utf-8-sig"))
        if not isinstance(patch, dict):
            raise ValueError("A constraint patch must be a JSON object")
        contract, metadata = apply_constraint_patch(board, patch, base)
    else:
        text = args.text_file.read_text(encoding="utf-8-sig") if args.text_file else args.text
        if args.emit_prompt:
            prompt = build_harness_prompt(board, text, base)
            if args.out:
                _write_cli_output(args.out, prompt)
            return {"prompt": prompt}, prompt
        contract, metadata = compile_constraints(board, text, base_contract=base, mode=args.mode)

    serialized = contract.model_dump_json(indent=2)
    if args.out:
        _write_cli_output(args.out, serialized)
    if not args.json:
        for warning in metadata.get("warnings", []):
            print(f"Warning: {warning}", file=sys.stderr)
    return metadata | {"contract": contract.model_dump(mode="json")}, serialized


def _sch_to_pcb_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .eprj3 import create_blank_pcb_from_schematic

    result = create_blank_pcb_from_schematic(
        args.project_path, args.out_dir, copper_layers=args.layers, board_size_mm=args.board_size,
    )
    w, h = result["board_size_mm"]
    return result, (f"PCB  {result['pcb_path']}\n{w:g} × {h:g} mm, {result['copper_layers']} layers, "
                    f"{result['component_count']} components")


def _coopt_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from cpco.orchestrator import CoOptConfig, run_coopt_project

    if args.validate and args.out_dir is None and not args.write_back:
        raise ValueError("--validate requires --out-dir or --write-back")
    report = run_coopt_project(
        args.project_path, contract_path=args.constraints, placement_engine_spec=args.placement_engine,
        intent_patch_path=args.intent_patch,
        config=CoOptConfig(enable_teardrops=args.teardrops, enable_stitch_vias=args.stitch_vias,
                           enable_crystal_guard=args.crystal_guard),
        routing_engine_spec=args.routing_engine, max_iterations=args.iterations, out_dir=args.out_dir,
        write_back=args.write_back, allow_partial_writeback=args.allow_partial_writeback, replace_unlocked_routes=not args.keep_existing_routes,
        emit_report_html=not args.no_report, run_validate=args.validate, run_native_drc=args.native_drc,
        time_budget_s=args.time_budget, placer_mode=args.placer, repour_mode=args.repour,
        agent_mode=args.agent_mode, agent_intents=tuple(args.agent_intent),
        review_rounds=args.review_rounds, agent_harness_dir=args.agent_harness_dir,
    )
    lines = [
        f"{report.project_name} co-optimization ({report.engine_backend})",
        f"Best iteration {report.best_iteration} | score {report.baseline_metrics.composite_score:.2f}"
        f" → {report.best_metrics.composite_score:.2f} | routed {report.best_metrics.routed_ratio:.1%}",
    ]
    if report.connected_endpoints is not None and report.total_endpoints is not None:
        lines.append(
            f"Endpoints  {report.connected_endpoints}/{report.total_endpoints} "
            f"({(report.endpoint_connectivity_ratio or 0.0):.1%}) | Tier-0 {report.tier0_violations}"
        )
    if report.repour_summary and report.repour_summary.get("status") not in (None, "off"):
        lines.append(
            f"Re-pour  {report.repour_summary.get('status')} "
            f"(agree={report.repour_summary.get('connectivity_agreement')})"
        )
    if report.native_drc_summary:
        drc = report.native_drc_summary
        lines.append(f"Native PCB_Drc  {drc['native_drc_status']} | {drc['error_count']} errors, "
                     f"{drc['warning_count']} warnings")
    if report.release_status:
        lines.append(f"Release  {report.release_tier} | {report.release_status} "
                     + ", ".join(report.release_blocking_reasons))
    if report.candidate_pcb_path:
        lines.append(f"Candidate  {report.candidate_pcb_path}")
    if report.agent_loop:
        al = report.agent_loop
        lines.append(
            f"Agent ({al['mode']})  tokens={al['total_tokens']} "
            f"(calls={al['total_api_calls']}, estimated={al['estimated']}) | verdict={al['downstream_verdict']}"
        )
    if report.writeback_pcb_path:
        lines.append(f"PCB  {report.writeback_pcb_path}")
    if report.report_html_path:
        lines.append(f"Report  {report.report_html_path}")
    if report.validation_summary is not None:
        lines.append(f"Validation  {report.validation_summary['error']} errors"
                     f", {report.validation_summary.get('warning', 0)} warnings")
    return report.model_dump(mode="json"), "\n".join(lines)


def _resume_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from cpco.orchestrator import run_eco_project

    if args.validate and args.out_dir is None and not args.write_back:
        raise ValueError("--validate requires --out-dir or --write-back")
    report = run_eco_project(
        args.project_path,
        args.eco_patch,
        contract_path=args.constraints,
        contract_overlay=args.contract_overlay,
        routing_engine_spec=args.routing_engine,
        out_dir=args.out_dir,
        write_back=args.write_back,
        allow_partial_writeback=args.allow_partial_writeback,
        emit_report_html=not args.no_report,
        run_validate=args.validate,
        run_native_drc=args.native_drc,
        time_budget_s=args.time_budget,
    )
    eco = report.eco_report or {}
    status_label = "ACCEPTED" if eco.get("accepted") else "ROLLED_BACK"
    lines = [
        f"{report.project_name} controlled ECO ({status_label})",
        f"Unfrozen {len(eco.get('unfrozen_comp_ids', []))} | protected {len(eco.get('protected_comp_ids', []))} "
        f"| rerouted nets {len(eco.get('rerouted_nets', []))}",
    ]
    if eco.get("rejection_reasons"):
        lines.append("Rejected  " + ", ".join(eco["rejection_reasons"]))
    if report.release_status:
        lines.append(f"Release  {report.release_tier} | {report.release_status} "
                     + ", ".join(report.release_blocking_reasons))
    if report.candidate_pcb_path:
        lines.append(f"Candidate  {report.candidate_pcb_path}")
    if report.writeback_pcb_path:
        lines.append(f"PCB  {report.writeback_pcb_path}")
    if report.report_html_path:
        lines.append(f"Report  {report.report_html_path}")
    if report.validation_summary is not None:
        lines.append(f"Validation  {report.validation_summary['error']} errors"
                     f", {report.validation_summary.get('warning', 0)} warnings")
    return report.model_dump(mode="json"), "\n".join(lines)


def _positive_iterations(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("iterations must be >= 1")
    return count


def _benchmark_candidate(value: str):
    from .benchmark import EngineCandidate

    fields = [part.strip() for part in value.split("|", maxsplit=2)]
    if len(fields) != 3 or not all(fields):
        raise argparse.ArgumentTypeError("expected LABEL|PLACER_SPEC|ROUTER_SPEC")
    label, placer, router = fields
    return EngineCandidate(label=label, placement_engine=placer, routing_engine=router)


def _benchmark_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .benchmark import render_benchmark_markdown, run_benchmark

    report = run_benchmark(
        args.project_path, args.candidate, contract_path=args.constraints, max_iterations=args.iterations,
        out_dir=args.out_dir, run_validate=args.validate, emit_html=not args.no_html,
    )
    return report.model_dump(mode="json"), render_benchmark_markdown(report).rstrip()


def _drc_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from .eprj3 import run_pcb_drc

    report = run_pcb_drc(args.path, contract_path=args.constraints, attempt_native=not args.no_native,
                         allow_headless=args.headless)
    lines = [
        f"PCB  {report.pcb_path}",
        f"Native PCB_Drc  {report.native_drc_status} — {report.native_drc_note}",
        f"Geometric pre-DRC  {report.pre_drc_summary['hard_violations']} hard violations",
    ]
    if report.format_validate_errors is not None:
        lines.append(f"Format validation  {report.format_validate_errors} errors, "
                     f"{report.format_validate_warnings} warnings")
    for violation in report.violations:
        refs = f" ({', '.join(violation.refs)})" if violation.refs else ""
        lines.append(f"{violation.source} {violation.severity} [{violation.code}] {violation.message}{refs}")
    return report.model_dump(mode="json"), "\n".join(lines)


def _query_cli(args: argparse.Namespace) -> tuple[dict, str]:
    from coopt_v2.query import EngineeringSession, QueryResult, dispatch_tool
    from coopt_v2.query.session import _source_digest

    params = json.loads(args.args_file.read_text(encoding="utf-8-sig") if args.args_file else args.args)
    if not isinstance(params, dict):
        raise ValueError("Tool arguments must be a JSON object")
    if args.mode is not None and params.setdefault("mode", args.mode) != args.mode:
        raise ValueError("Conflicting query modes")
    project = args.project_path.resolve()
    contract = args.constraints.resolve() if args.constraints else None
    cache = None
    result = None
    if args.cache_dir:
        directory = args.cache_dir.resolve()
        if directory.is_relative_to(project.parent):
            raise ValueError("--cache-dir must be outside the project directory")
        source = _source_digest(project, contract)
        key = json.dumps([source, str(project), str(contract), args.tool, params, args.contract_overlay],
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
        cache = directory / (sha256(key.encode()).hexdigest() + ".json")
        if cache.is_file() and not cache.is_symlink():
            try:
                result = QueryResult.model_validate_json(cache.read_bytes())
            except ValueError:
                pass  # Ignore incomplete cache entries.

    if result is None:
        session = EngineeringSession.from_path(project, contract_path=contract,
                                               contract_overlay=args.contract_overlay)
        result = dispatch_tool(session, args.tool, params)
        if cache and session.source_digest == source:
            cache.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Exclusive creation prevents overwriting links or a concurrent writer.
                with cache.open("x", encoding="utf-8") as stream:
                    stream.write(result.model_dump_json())
            except FileExistsError:
                pass
    data = result.model_dump(mode="json")
    return data, f"{args.tool} ({result.status})\n{json.dumps(data, ensure_ascii=False, indent=2)}"


def _parser() -> argparse.ArgumentParser:
    from coopt_v2.query import P1_TOOL_NAMES

    parser = argparse.ArgumentParser(prog="cpco", description="Inspect EasyEDA Pro projects and PCB data.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    query = commands.add_parser("query", help="Run a read-only engineering query")
    query.add_argument("project_path", type=Path, metavar="PROJECT_OR_PCB")
    query.add_argument("tool", choices=P1_TOOL_NAMES)
    query.add_argument("--mode", help="Query mode (also accepted in --args)")
    arguments = query.add_mutually_exclusive_group()
    arguments.add_argument("--args", default="{}", help="JSON object of tool arguments")
    arguments.add_argument("--args-file", type=Path, help="Read tool arguments from a UTF-8 JSON file")
    query.add_argument("--cache-dir", type=Path, help="Cache results outside the project directory")
    query.set_defaults(handler=_query_cli)
    server = commands.add_parser("mcp-server", help="Serve read-only engineering queries over stdio")
    server.add_argument("--project", type=Path)
    for command in (query, server):
        command.add_argument("--constraints", type=Path)
        command.add_argument("--contract-overlay", action="store_true")

    doctor = commands.add_parser("doctor", help="Check the installed desktop CLI and editor mode")
    importer = commands.add_parser("import-epro2", help="Import an archive as an .eprj3 folder project")
    importer.add_argument("epro2_path", type=Path)
    importer.add_argument("--out-dir", type=Path, required=True)
    blank = commands.add_parser("sch-to-pcb", help="Create a blank PCB from a schematic using headless EasyEDA Pro")
    blank.add_argument("project_path", type=Path, metavar="PROJECT")
    blank.add_argument("--out-dir", type=Path, required=True, help="New or empty output directory")
    blank.add_argument("--layers", type=int, default=2, help="Even copper layer count (2–32)")
    blank.add_argument("--board-size", type=_anchor_mm, metavar="W,H", help="Width and height in mm (default auto)")
    blank.set_defaults(handler=_sch_to_pcb_cli)
    inspect = commands.add_parser("inspect", help="Summarize an .eprj3 project or .epcb2 board")
    inspect.add_argument("path", type=Path)
    validate = commands.add_parser("validate", help="Validate an EasyEDA Pro stream file")
    validate.add_argument("file_path", type=Path)
    mode = validate.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="Disable lenient validation")
    mode.add_argument("--lenient", dest="strict", action="store_false", help="Allow schema warnings (default)")
    validate.set_defaults(strict=False)
    decompile = commands.add_parser("decompile", help="Discover and extract reusable hardware packs")
    decompile.add_argument("--list-only", action="store_true", help="List modules without writing packs")
    decompile.add_argument("--emit-selector", type=Path, metavar="HTML", help="Write the module selector")
    decompile.set_defaults(handler=_decompile_cli)
    export = commands.add_parser("pack-export", help="Build an open-source hardware pack bundle")
    export.add_argument("--select-file", type=Path, help="Module selection JSON")
    export.add_argument("--no-include-project", action="store_true", help="Omit the source project copy")
    export.add_argument("--no-selector", action="store_true", help="Omit the module selector")
    export.set_defaults(handler=_export_cli)
    for command in (decompile, export):
        command.add_argument("project_path", type=Path, metavar="PROJECT")
        command.add_argument("--out-dir", type=Path, required=True)
        command.add_argument("--modules", type=_module_ids, metavar="ID1,ID2", help="Filter by pack ID")
        command.add_argument("--mode", choices=("rigid", "elastic"), default="rigid", help="Default placement mode")

    install = commands.add_parser("pack-install", help="Install a hardware pack into a folder project")
    install.add_argument("project_path", type=Path, metavar="PROJECT")
    install.add_argument("pack_dir", type=Path)
    install.add_argument("--mode", choices=("rigid", "elastic"), help="Override the pack's default placement mode")
    install.add_argument("--net-map", type=_net_mapping, action="append", default=[], metavar="OLD=NEW")
    install.add_argument("--constraints", type=Path, help="Target constraint contract JSON")
    install.add_argument("--sch-only", action="store_true", help="Install only to the schematic")
    install.add_argument("--anchor", type=_anchor_mm, metavar="X,Y", help="Set the PCB anchor in millimeters")
    install.set_defaults(handler=_install_cli)

    selector = commands.add_parser("pack-selector", help="Write the module selector HTML")
    selector.add_argument("project_path", type=Path, metavar="PROJECT")
    selector.add_argument("--out", type=Path, required=True)
    selector.set_defaults(handler=_selector_cli)

    compiler = commands.add_parser("compile-constraints", help="Compile instructions or apply a JSON constraint patch")
    compiler.add_argument("project_path", type=Path, metavar="PROJECT")
    source = compiler.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Constraint instructions")
    source.add_argument("--text-file", type=Path, help="Read constraint instructions from a UTF-8 file")
    source.add_argument("--apply-json", type=Path, help="Apply a constraint patch from JSON")
    compiler.add_argument("--base", type=Path, help="Base constraint contract JSON")
    compiler.add_argument("--out", type=Path, help="Write the result to this file")
    compiler.add_argument("--mode", choices=("auto", "rule", "api"), default="auto")
    compiler.add_argument("--emit-prompt", action="store_true", help="Output the harness prompt")
    compiler.set_defaults(handler=_compile_cli)

    coopt = commands.add_parser("coopt", help="Co-optimize placement and routing")
    coopt.add_argument("project_path", type=Path, metavar="PROJECT")
    coopt.add_argument("--constraints", type=Path)
    coopt.add_argument("--intent-patch", type=Path, help="Compile a JSON intent patch against the V2 contract")
    coopt.add_argument("--placement-engine", default="builtin")
    coopt.add_argument("--routing-engine", default="builtin")
    coopt.add_argument("--iterations", type=_positive_iterations, default=3)
    coopt.add_argument("--time-budget", type=float, default=45.0)
    coopt.add_argument("--placer", choices=("cpsat", "port_channel"), default="cpsat")
    coopt.add_argument("--repour", choices=("auto", "native", "off"), default="auto")
    coopt.add_argument("--agent-mode", choices=("off", "rule", "api", "harness"), default="off")
    coopt.add_argument("--agent-intent", action="append", default=[])
    coopt.add_argument("--review-rounds", type=int, default=1)
    coopt.add_argument("--agent-harness-dir", type=Path)
    coopt.add_argument("--out-dir", type=Path)
    coopt.add_argument("--write-back", action="store_true")
    coopt.add_argument("--allow-partial-writeback", action="store_true",
                       help="Permit --write-back to overwrite the source even when release checks fail")
    coopt.add_argument("--teardrops", action=argparse.BooleanOptionalAction, default=True,
                       help="Generate native copper tapers on clear router exits (default on)")
    coopt.add_argument("--stitch-vias", action=argparse.BooleanOptionalAction, default=True,
                       help="Anchor open ground pour islands with stitching vias (default on)")
    coopt.add_argument("--crystal-guard", action=argparse.BooleanOptionalAction, default=True,
                       help="Add ground via fences and guard traces around crystal keepouts (default on)")
    coopt.add_argument("--keep-existing-routes", action="store_true")
    coopt.add_argument("--no-report", action="store_true")
    coopt.add_argument("--validate", action="store_true")
    coopt.add_argument("--native-drc", action="store_true", help="Check the written PCB in an isolated headless project")
    coopt.set_defaults(handler=_coopt_cli)

    resume = commands.add_parser("resume", help="Apply a controlled local ECO patch with atomic rollback")
    resume.add_argument("project_path", type=Path, metavar="PROJECT")
    resume.add_argument("--eco-patch", type=Path, required=True, help="JSON EcoRequest patch file")
    resume.add_argument("--constraints", type=Path)
    resume.add_argument("--contract-overlay", action="store_true")
    resume.add_argument("--routing-engine", default="builtin")
    resume.add_argument("--time-budget", type=float)
    resume.add_argument("--out-dir", type=Path)
    resume.add_argument("--write-back", action="store_true")
    resume.add_argument("--allow-partial-writeback", action="store_true",
                        help="Permit --write-back to overwrite the source even when release checks fail")
    resume.add_argument("--no-report", action="store_true")
    resume.add_argument("--validate", action="store_true")
    resume.add_argument("--native-drc", action="store_true", help="Check the written PCB in an isolated headless project")
    resume.set_defaults(handler=_resume_cli)

    benchmark = commands.add_parser("benchmark", help="Compare placement and routing engine candidates")
    benchmark.add_argument("project_path", type=Path, metavar="PROJECT")
    benchmark.add_argument("--candidate", action="append", type=_benchmark_candidate,
                           metavar="LABEL|PLACER_SPEC|ROUTER_SPEC")
    benchmark.add_argument("--constraints", type=Path)
    benchmark.add_argument("--iterations", type=_positive_iterations, default=3)
    benchmark.add_argument("--out-dir", type=Path)
    benchmark.add_argument("--validate", action="store_true")
    benchmark.add_argument("--no-html", action="store_true")
    benchmark.set_defaults(handler=_benchmark_cli)

    drc = commands.add_parser("drc", help="Check PCB geometry, stream format, and native DRC when available")
    drc.add_argument("path", type=Path, metavar="PROJECT_OR_PCB")
    drc.add_argument("--constraints", type=Path)
    drc.add_argument("--no-native", action="store_true")
    drc.add_argument("--headless", action="store_true", help="Allow an isolated native check when no matching tab is open")
    drc.set_defaults(handler=_drc_cli)

    for command in (doctor, importer, blank, inspect, validate, decompile, install, export, selector, compiler, coopt,
                    resume, benchmark, drc, query):
        command.add_argument("--json", action="store_true", help="Print JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    from cpco.spi import EngineError

    args = _parser().parse_args(argv)
    if args.command == "mcp-server":
        from .mcp_server import MCPServer

        return MCPServer(default_project=args.project, default_contract=args.constraints,
                         contract_overlay=args.contract_overlay).serve_stdio()
    status = 0
    try:
        if args.command == "inspect":
            data = _board_summary(load_board(args.path))
            message = _inspect_text(data)
        elif args.command == "doctor":
            data = LcedaCli().doctor()
            status = 0 if data["available"] else 1
            message = _doctor_text(data)
        elif args.command == "import-epro2":
            data = LcedaCli().import_epro2(args.epro2_path, args.out_dir)
            message = "\n".join(data["project_paths"])
        elif args.command == "validate":
            data = LcedaCli().validate_file(args.file_path, lenient=not args.strict)
            status = int(data["summary"]["error"] > 0)
            message = _validation_text(data)
        else:
            data, message = args.handler(args)
            if args.command == "coopt":
                status = int((data["validation_summary"] or {}).get("error", 0) > 0)
            elif args.command == "resume":
                accepted = bool((data.get("eco_report") or {}).get("accepted"))
                val_err = (data["validation_summary"] or {}).get("error", 0) > 0
                status = int((not accepted) or val_err)
            elif args.command == "benchmark":
                status = int(any((entry["validation_errors"] or 0) > 0 for entry in data["entries"]))
            elif args.command == "drc":
                status = int(not data["passed"])
            elif args.command == "query":
                status = int(data["status"] == "error")
    except (OSError, ValueError, LcedaCliError, EngineError) as exc:
        detail = "\n".join([str(exc), *getattr(exc, "__notes__", [])])
        if args.json:
            print(json.dumps({"error": detail}, ensure_ascii=False))
        else:
            print(f"cpco: {detail}", file=sys.stderr)
        return 1
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else message)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
