"""Route a temporary JLCEDA project through Specctra DSN/SES and FreeRouting."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from coopt_v2.adapters.eprj3_v2 import load_board_v2, writeback_v2
from coopt_v2.eval.auditor import audit_board_v2
from coopt_v2.protocol import PlacementPlanV2, RoutingResultV2
from cpco.engines.coopt_v2_bridge import build_v1_feedback, contract_v1_to_v2
from cpco.eprj3 import LcedaCli, LcedaCliError, RecordStream, load_board
from cpco.eprj3.headless import ready_session, stage_project
from cpco.spi import EngineError, RoutingEngine, RoutingOutput, RoutingRequest, RoutingResult


_EXPORT = """
const file = await eda.pcb_ManufactureData.getDsnFile('board.dsn');
return {text: await file.text()};
"""
_IMPORT = """
const file = new File([new Uint8Array(SES_BYTES)], 'board.ses', {type:'text/plain'});
if (await eda.pcb_Document.importAutoRouteSesFile(file) === false)
    throw new Error('SES import failed');
"""
_REPOUR = """
if (await eda.pcb_PrimitivePour.rebuildAllCopperRegions() === false)
    throw new Error('Copper rebuild failed');
"""
_SAVE = """
return {saved: await eda.pcb_Document.save()};
"""


def _executable(explicit: str | Path | None) -> str:
    configured = explicit or os.environ.get("CPCO_FREEROUTING_EXE")
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return str(path.resolve())
    elif found := shutil.which("freerouting-cli") or shutil.which("freerouting"):
        return str(Path(found).resolve())
    raise EngineError("FreeRouting executable not found. Set CPCO_FREEROUTING_EXE to a valid "
                      "executable or add freerouting-cli to PATH.")


class FreeRoutingSPIEngine(RoutingEngine):
    name = "freerouting_spi"

    def __init__(self, freerouting_exe: str | Path | None = None, *,
                 max_passes: int = 50, timeout_s: float = 180.0):
        if max_passes < 1 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Expected positive max_passes and a finite positive timeout_s")
        self.freerouting_exe = freerouting_exe
        self.max_passes = max_passes
        self.timeout_s = timeout_s

    def _freeroute(self, exe: str, root: Path, text: str) -> bytes:
        dsn, ses = root / "board.dsn", root / "board.ses"
        dsn.write_bytes(text.encode("utf-8"))
        cmd = [exe, "-de", str(dsn), "-do", str(ses), "-mp", str(self.max_passes), "-l", "en"]
        try:
            proc = subprocess.run(cmd, cwd=root, timeout=self.timeout_s, capture_output=True)
        except subprocess.TimeoutExpired as exc:
            raise EngineError(f"FreeRouting timed out after {self.timeout_s:g}s") from exc
        if proc.returncode or not ses.is_file() or not ses.stat().st_size:
            detail = (proc.stderr or proc.stdout or b"")[-1000:].decode("utf-8", errors="replace")
            raise EngineError(f"FreeRouting failed to produce SES (exit {proc.returncode}): {detail}")
        return ses.read_bytes()

    def route(self, request: RoutingRequest) -> RoutingOutput:
        project = Path(request.board.project_path).resolve()
        if project.suffix.lower() != ".eprj3" or not project.is_file():
            raise EngineError("FreeRouting requires an existing .eprj3 in board.project_path")
        exe = _executable(self.freerouting_exe)
        try:
            with TemporaryDirectory(prefix="cpco-freerouting-") as folder:
                root = Path(folder)
                staged, pcb = stage_project(project, root)
                placement = PlacementPlanV2.model_validate(request.placement.model_dump())
                writeback_v2(pcb, placement, RoutingResultV2(), pcb,
                             replace_unlocked=True, clear_unlocked_fills=True)
                stream = RecordStream.load(pcb)
                index = next(stream.sections("PCB")).doc_index
                has_pours = any(r.kind == "POUR" for r in stream.active_records(index))
                cli = LcedaCli(timeout=self.timeout_s)
                with ready_session(cli, staged, root, self.timeout_s) as invoke:
                    exported = invoke(_EXPORT)
                    text = exported.get("text") if isinstance(exported, dict) else None
                    if not isinstance(text, str) or not text.strip():
                        raise EngineError("JLCEDA returned an empty or invalid DSN")
                    ses = self._freeroute(exe, root, text)
                    script = _IMPORT.replace("SES_BYTES", json.dumps(list(ses), separators=(",", ":")))
                    saved = invoke(script + (_REPOUR if has_pours else "") + _SAVE)
                    if not isinstance(saved, dict) or not saved.get("saved"):
                        raise EngineError("JLCEDA failed to save the imported SES")

                routed = load_board(pcb)
                board_v2 = load_board_v2(pcb)
                audit = audit_board_v2(board_v2, contract=contract_v1_to_v2(board_v2, request.contract))
                feedback = build_v1_feedback(request.board, request.placement, request.contract,
                                             audit, iteration=request.iteration)
                return RoutingOutput(
                    result=RoutingResult(engine_name=self.name, tracks=routed.tracks, vias=routed.vias),
                    feedback=feedback,
                )
        except (LcedaCliError, OSError, ValueError) as exc:
            raise EngineError(f"FreeRouting failed for {project}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        request = RoutingRequest.model_validate_json(args.input.read_bytes())
        output = FreeRoutingSPIEngine().route(request)
        args.output.write_text(output.model_dump_json(), encoding="utf-8")
    except (EngineError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
