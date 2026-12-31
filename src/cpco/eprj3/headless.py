"""Isolated folder projects and sequential desktop editor calls."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from typing import Any

from .cli_bridge import LcedaCli, LcedaCliError
from .reader import resolve_project_files


def stage_project(project: Path, root: Path, override: Path | None = None) -> tuple[Path, Path]:
    project, root = project.resolve(strict=True), root.resolve()
    source = resolve_project_files(project)["pcb_path"]
    directory = project.parent / "pcb"
    excluded = {root}
    if override is not None:
        override = override.resolve(strict=True)
        if override.suffix.lower() != ".epcb2":
            raise ValueError("Expected an .epcb2 override")
        excluded.add(override)
    if (directory.is_symlink() or source.is_symlink() or source.parent != directory
            or not source.is_file() or any(p not in (source, override) for p in directory.glob("*.epcb2"))):
        raise ValueError("Expected a single regular PCB in the .eprj3 project")

    def ignore(directory, names):
        return [name for name in names if (Path(directory) / name).is_symlink()
                or (Path(directory) / name).resolve() in excluded]

    stage = root / "project"
    shutil.copytree(project.parent, stage, ignore=ignore, symlinks=True)
    pcb = stage / source.relative_to(project.parent)
    if override is not None:
        shutil.copyfile(override, pcb)
    return stage / project.name, pcb


_READY = """
let pcb;
const deadline = Date.now() + 30000;
do {
    await eda.dmt_Project.waitForReady();
    const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
    if (pcbs && pcbs.length > 1) throw new Error('Ambiguous PCB document');
    pcb = pcbs?.[0] || await eda.dmt_Pcb.getCurrentPcbInfo();
    if (pcb?.uuid) break;
    await new Promise(resolve => setTimeout(resolve, 250));
} while (Date.now() < deadline);
if (!pcb?.uuid) throw new Error('Project PCB readiness timeout');
const tabId = await eda.dmt_EditorControl.openDocument(pcb.uuid);
if (!tabId || !await eda.dmt_EditorControl.waitForDocumentReady(tabId))
    throw new Error('PCB document did not become ready');
"""


@contextmanager
def ready_session(cli: LcedaCli, project: Path, root: Path,
                  timeout_s: float, *, ready_script: str = _READY) -> Iterator[Callable[[str], Any]]:
    """Run the readiness check and first operation in one editor invocation."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Expected a positive finite timeout")
    opened = cli._value("open", "--path", str(project), "--headless", "true")
    session = opened.get("sessionId") if isinstance(opened, dict) else opened
    if not session:
        raise LcedaCliError("No headless lceda-pro session returned")
    try:
        prefix = ready_script

        def invoke(code: str) -> Any:
            nonlocal prefix
            script = root / "invoke.js"
            script.write_text(prefix + code, encoding="utf-8")
            value = cli._value("invoke", "--session", str(session), "--code-file", str(script),
                               "--timeout", str(max(1, int(timeout_s * 1000))))
            prefix = ""
            return value

        yield invoke
    finally:
        cli._value("session", "close", "--session", str(session), "--destroy")
