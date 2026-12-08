"""CircuitPack-CoOpt command line."""

import argparse
import json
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cpco", description="Inspect EasyEDA Pro projects and PCB data.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the installed desktop CLI and editor mode")
    importer = commands.add_parser("import-epro2", help="Import an archive as an .eprj3 folder project")
    importer.add_argument("epro2_path", type=Path)
    importer.add_argument("--out-dir", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Summarize an .eprj3 project or .epcb2 board")
    inspect.add_argument("path", type=Path)
    validate = commands.add_parser("validate", help="Validate an EasyEDA Pro stream file")
    validate.add_argument("file_path", type=Path)
    mode = validate.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="Disable lenient validation")
    mode.add_argument("--lenient", dest="strict", action="store_false", help="Allow schema warnings (default)")
    validate.set_defaults(strict=False)
    for command in (doctor, importer, inspect, validate):
        command.add_argument("--json", action="store_true", help="Print JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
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
        else:
            data = LcedaCli().validate_file(args.file_path, lenient=not args.strict)
            status = int(data["summary"]["error"] > 0)
            message = _validation_text(data)
    except (OSError, ValueError, LcedaCliError) as exc:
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
