"""Native copper rebuild isolated from the source project."""

import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

from cpco.eprj3.cli_bridge import LcedaCli, LcedaCliError


_REBUILD = """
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
const poured = await eda.pcb_PrimitivePour.rebuildAllCopperRegions();
if (poured === false) throw new Error('Copper rebuild failed');
const saved = await eda.pcb_Document.save();
if (!saved) throw new Error('PCB save failed');
return {saved, pouredCount: Array.isArray(poured) ? poured.length : null};
"""


def can_native_repour(project_path, *, cli=None) -> bool:
    path = Path(project_path)
    if path.suffix.lower() != ".eprj3" or not path.is_file():
        return False
    try:
        return bool((cli or LcedaCli()).detect().get("available"))
    except (OSError, LcedaCliError):
        return False


def rebuild_pours_headless(project_path, routed_epcb2_path, out_epcb2_path, *, cli=None, timeout_s=90.0) -> dict:
    start = monotonic()
    project = Path(project_path).resolve()
    if project.suffix.lower() != ".eprj3" or not project.is_file():
        raise ValueError("Native re-pour requires an existing .eprj3 project")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Expected a positive finite timeout")
    routed, output = Path(routed_epcb2_path).resolve(), Path(out_epcb2_path).absolute()
    if routed.suffix.lower() != ".epcb2" or output.suffix.lower() != ".epcb2":
        raise ValueError("Expected .epcb2 input and output")
    pcb_dir = project.parent / "pcb"
    if not pcb_dir.is_dir():
        pcb_dir = project.parent
    pcbs = [p for p in pcb_dir.glob("*.epcb2") if p.resolve() not in (routed, output.resolve())]
    if (len(pcbs) != 1 or output.is_symlink() or output.resolve() in (project, routed)
            or pcb_dir.is_symlink() or pcbs[0].is_symlink()):
        raise ValueError("Expected one source PCB and a separate native output path")
    cli = cli or LcedaCli(timeout=timeout_s)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".repour-") as tmp:
        root = Path(tmp).resolve()
        stage = root / "project"
        excluded = {root, routed, output.resolve()}

        def ignore(directory, names):
            return [name for name in names if (Path(directory) / name).is_symlink()
                    or (Path(directory) / name).resolve() in excluded]

        shutil.copytree(project.parent, stage, ignore=ignore, symlinks=True)
        pcb = stage / pcbs[0].relative_to(project.parent)
        shutil.copyfile(routed, pcb)
        before = pcb.read_bytes()
        script = root / "repour.js"
        script.write_text(_REBUILD, encoding="utf-8")
        opened = cli._value("open", "--path", str(stage / project.name), "--headless", "true")
        session = opened.get("sessionId") if isinstance(opened, dict) else opened
        if not session:
            raise RuntimeError("No headless lceda-pro session returned")
        try:
            result = cli._value("invoke", "--session", str(session), "--code-file", str(script),
                                "--timeout", str(max(1, int(timeout_s * 1000))))
            if result is False or isinstance(result, dict) and result.get("saved") is False:
                raise RuntimeError("Native PCB save failed")
        finally:
            cli._value("session", "close", "--session", str(session), "--destroy")
        after = pcb.read_bytes()
        count = after.count(b'"POURED"')
        if before == after or not after or (b'"POUR"' in before and not count):
            raise RuntimeError("Native save did not update the PCB with rebuilt copper")
        validation = cli.validate_file(pcb, lenient=True)
        if validation.get("summary", {}).get("error") != 0:
            raise RuntimeError("Native PCB validation failed")
        pcb.replace(output)
    return dict(ok=True, mode="native_lceda_repour", poured_count=count,
                elapsed_ms=round((monotonic() - start) * 1000), validation=validation)
