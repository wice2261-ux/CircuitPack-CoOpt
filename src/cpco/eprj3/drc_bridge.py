"""Check stored PCB geometry and optionally run DRC in the visible editor."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .cli_bridge import LcedaCli, LcedaCliError
from .reader import load_board, resolve_project_files
from .stream import RecordStream


class DrcViolation(BaseModel):
    source: Literal["native_pcb_drc", "format_validate", "geometric_pre_drc"]
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    refs: list[str] = Field(default_factory=list)


class DrcReport(BaseModel):
    schema_version: str = "1.0"
    project_path: str
    pcb_path: str
    native_drc_available: bool
    native_drc_status: Literal["executed", "editor_disconnected", "cli_unavailable", "error"]
    native_drc_note: str = ""
    format_validate_errors: int | None = None
    format_validate_warnings: int | None = None
    pre_drc_summary: dict[str, int] = Field(default_factory=dict)
    violations: list[DrcViolation] = Field(default_factory=list)
    passed: bool


_GEOMETRIC_CHECKS = (
    ("overlap_count", "Component courtyard overlaps"),
    ("keepout_violation_count", "Component or track keepout violations"),
    ("out_of_board_count", "Components outside the board outline bounding box"),
    ("layer_policy_violation_count", "Components on a disallowed side"),
)


def _geometric_check(project_or_pcb: Path, contract_path: str | Path | None) -> dict[str, int]:
    from cpco.ir import ConstraintContract
    from cpco.orchestrator import evaluate_iteration
    from cpco.spi import PlacementPlan, RoutingFeedback, RoutingOutput, RoutingResult

    board = load_board(project_or_pcb)
    constraints = Path(contract_path) if contract_path is not None else project_or_pcb.with_name("cpco_constraints.json")
    contract = (
        ConstraintContract.model_validate_json(constraints.read_text(encoding="utf-8-sig"))
        if contract_path is not None or constraints.is_file()
        else ConstraintContract()
    )
    metrics = evaluate_iteration(
        board, PlacementPlan(engine_name="geometric_pre_drc", poses=[]),
        RoutingOutput(
            result=RoutingResult(engine_name="geometric_pre_drc", tracks=board.tracks, vias=board.vias),
            feedback=RoutingFeedback(),
        ),
        contract,
    )
    summary = {key: getattr(metrics, key) for key, _ in _GEOMETRIC_CHECKS}
    return summary | {"hard_violations": metrics.hard_violation_count}


def _format_violations(value: dict) -> list[DrcViolation]:
    return [
        DrcViolation(
            source="format_validate", severity=problem["severity"], code=problem.get("code") or "FORMAT_VALIDATE",
            message=problem.get("message") or problem.get("code") or "Stream validation issue",
            refs=[f"line {problem['fileLine']}"] if "fileLine" in problem else [],
        )
        for problem in value.get("problems", []) if problem.get("severity") in ("error", "warning", "info")
    ]


def _native_violations(result: object) -> list[DrcViolation]:
    # getDrcResult() exposes the violation count and completion state independently.
    if (not isinstance(result, dict) or result.get("state") not in ("passed", "failed")
            or result.get("failedItems") != 0 or not isinstance(result.get("violations"), list)
            or len(result["violations"]) != result.get("totalCount")
            or (result["state"] == "failed" and not result["violations"])):
        raise LcedaCliError("Native PCB_Drc returned incomplete or malformed results")
    violations = []
    for item in result["violations"]:
        if not isinstance(item, dict) or not item.get("errorType") or not item.get("explanation"):
            raise LcedaCliError("Native PCB_Drc returned a violation without a type or explanation")
        violations.append(DrcViolation(
            source="native_pcb_drc", severity=item.get("severity", "error"),
            code=item["errorType"], message=item["explanation"],
            refs=[item[key] for key in ("obj1", "obj2") if item.get(key)],
        ))
    return violations


def _matching_session_ids(cli: LcedaCli, project_or_pcb: Path, pcb: Path) -> list[str]:
    sessions = cli._value("session", "list")
    if not isinstance(sessions, list):
        raise LcedaCliError("Editor session list is malformed")
    ids = []
    for session in sessions:
        if (not isinstance(session, dict) or session.get("status") != "alive"
                or session.get("headless") is not False or not session.get("sessionId")
                or not session.get("path")):
            continue
        path = Path(session["path"]).resolve()
        matches = path == project_or_pcb or (
            project_or_pcb == pcb and path.suffix.lower() == ".eprj3" and path.parent / "pcb" == pcb.parent
        )
        if matches:
            ids.append(str(session["sessionId"]))
    return ids


def _run_native(cli: LcedaCli, project_or_pcb: Path, pcb: Path, report: DrcReport) -> None:
    doctor = cli.doctor()
    if doctor.get("available") is False:
        report.native_drc_status = "cli_unavailable"
        report.native_drc_note = doctor.get("error") or "JLCEDA Pro CLI is unavailable."
        return
    if doctor.get("doctor", doctor).get("connected") is not True:
        return
    sessions = _matching_session_ids(cli, project_or_pcb, pcb)
    if not sessions:
        return
    header = next(RecordStream.load(pcb).sections("PCB"), None)
    uuid = header.payload.get("uuid") if header else None
    if not uuid:
        raise LcedaCliError("PCB stream has no document UUID to match to the active editor tab")
    script = f"""
const doc = await eda.dmt_SelectControl.getCurrentDocumentInfo();
if (!doc || doc.documentType !== 3 || doc.uuid !== {json.dumps(uuid)}) {{
    return {{documentMatched: false}};
}}
const details = await eda.pcb_Drc.check(false, false, true);
if (!Array.isArray(details)) throw new Error('PCB_Drc did not return detailed results');
return await eda.pcb_Drc.getDrcResult();
"""
    for session in sessions:
        result = cli._value("invoke", "--session", session, "--code", script)
        if result == {"documentMatched": False}:
            continue
        report.violations.extend(_native_violations(result))
        report.native_drc_available = True
        report.native_drc_status = "executed"
        report.native_drc_note = "Native PCB_Drc checked the active PCB tab."
        return


def run_pcb_drc(
    project_or_pcb_path: str | Path,
    *,
    contract_path: str | Path | None = None,
    cli: LcedaCli | None = None,
    attempt_native: bool = True,
    strict: bool = False,
) -> DrcReport:
    """Run format validation and a geometric precheck, plus native DRC when available."""
    path = Path(project_or_pcb_path).resolve()
    pcb = resolve_project_files(path)["pcb_path"] if path.suffix.lower() == ".eprj3" else path
    report = DrcReport(
        project_path=str(path), pcb_path=str(pcb), native_drc_available=False,
        native_drc_status="editor_disconnected", passed=False,
        native_drc_note=(
            "Open the matching .eprj3 project in JLCEDA Pro and focus its PCB tab to run native PCB_Drc."
            if attempt_native else "Native PCB_Drc was disabled for this run."
        ),
        pre_drc_summary=_geometric_check(path, contract_path),
    )
    report.violations.extend(
        DrcViolation(source="geometric_pre_drc", severity="error", code=key.upper(), message=f"{message} ({count})")
        for key, message in _GEOMETRIC_CHECKS if (count := report.pre_drc_summary[key])
    )
    cli = cli if cli is not None else LcedaCli()
    if not cli.executable:
        report.native_drc_status = "cli_unavailable"
        report.native_drc_note = "Install the JLCEDA Pro desktop CLI for stream validation and native PCB_Drc."
    else:
        validation = cli.validate_file(pcb, lenient=True)
        report.format_validate_errors = validation["summary"]["error"]
        report.format_validate_warnings = validation["summary"].get("warning", 0)
        report.violations.extend(_format_violations(validation))
        if attempt_native:
            try:
                _run_native(cli, path, pcb, report)
            except (LcedaCliError, OSError, ValueError) as exc:
                report.native_drc_status = "error"
                report.native_drc_note = str(exc)

    native_errors = any(v.source == "native_pcb_drc" and v.severity == "error" for v in report.violations)
    if strict:
        report.passed = (report.format_validate_errors in (None, 0) and not native_errors
                         and report.pre_drc_summary["hard_violations"] == 0)
    else:
        report.passed = report.format_validate_errors == 0 and not native_errors
    return report
