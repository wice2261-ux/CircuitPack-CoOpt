"""Import a schematic into a new native board without reading the old PCB."""

from collections import Counter
from collections.abc import Sequence
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from cpco.ir import mm_to_mil

from .cli_bridge import LcedaCli, LcedaCliError
from .headless import ready_session

if TYPE_CHECKING:
    from coopt_v2.protocol import BoardIRv2


def sanitize_schematic_project(source: str | Path, out_dir: str | Path) -> Path:
    """Copy the schematic tree and detached project index to an empty directory."""
    index = Path(source).resolve(strict=True)
    if index.is_dir():
        projects = list(index.glob("*.eprj3"))
        if len(projects) != 1:
            raise ValueError(f"Expected one .eprj3 project in {index}")
        index = projects[0]
    if index.suffix.lower() != ".eprj3":
        raise ValueError(f"Expected an .eprj3 file: {index}")
    sch = index.parent / "sch"
    out = Path(out_dir).resolve()
    if out.is_relative_to(sch.resolve()) or (out.exists() and any(out.iterdir())):
        raise ValueError("Choose a new or empty output directory outside the schematic tree")
    project = json.loads(index.read_text(encoding="utf-8-sig"))
    if not isinstance(project, dict) or project.get("format", "folder") != "folder":
        raise ValueError(f"Expected a folder-format project: {index}")
    profile = project.setdefault("profile", {})
    profile.update(pcbs={}, panels={}, boards={})
    for schematic in (profile.get("schematics") or {}).values():
        schematic["board"] = ""
    project["pcb_count"] = 0
    shutil.copytree(sch, out / "sch", ignore=shutil.ignore_patterns("*.epcb2"))
    target = out / index.name
    target.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def auto_board_size_mm(board: "BoardIRv2") -> tuple[int, int]:
    """Reserve 3.2× courtyard area and 4 mm per edge for multi-part layouts."""
    from coopt_v2._geometry import courtyard_world

    area = max_width = max_height = 0.0
    for comp in board.components:
        area += courtyard_world(comp, comp).area
        x0, y0, x1, y1 = comp.courtyard_bbox.bounds
        max_width = max(max_width, x1 - x0)
        max_height = max(max_height, y1 - y0)
    aspect = 4 / 3
    padding = 8 if len(board.components) > 1 else 4
    height = max(math.sqrt(3.2 * area / aspect), (max_width + padding) / aspect, max_height + padding)
    return math.ceil(height * aspect), math.ceil(height)


_SCHEMATIC_READY = """
let sch;
const deadline = Date.now() + 30000;
do {
    await eda.dmt_Project.waitForReady();
    const schematics = await eda.dmt_Schematic.getAllSchematicsInfo();
    if (schematics?.length > 1) throw new Error('Ambiguous schematic document');
    sch = schematics?.[0];
    if (sch?.uuid) break;
    await new Promise(resolve => setTimeout(resolve, 250));
} while (Date.now() < deadline);
if (!sch?.uuid) throw new Error('Schematic readiness timeout');
"""

_IMPORT = """
const pcbUuid = await eda.dmt_Pcb.createPcb();
if (!pcbUuid) throw new Error('PCB creation failed');
await eda.dmt_Project.waitForReady();
const boardName = await eda.dmt_Board.createBoard(sch.uuid, pcbUuid);
if (!boardName) throw new Error('Schematic binding failed');
await eda.dmt_Project.waitForReady();
const tab = await eda.dmt_EditorControl.openDocument(pcbUuid);
if (!tab || !await eda.dmt_EditorControl.waitForDocumentReady(tab))
    throw new Error('New PCB did not become ready');
if (!await eda.pcb_Document.importChanges(sch.uuid, true))
    throw new Error('Schematic import failed');
if (layers > 2 && !await eda.pcb_Layer.setTheNumberOfCopperLayers(layers))
    throw new Error('Could not set copper layer count');
"""

_DRAW = """
const outline = eda.pcb_MathPolygon.createPolygon([0, 0, 'L', w, 0, w, h, 0, h, 0, 0]);
if (!await eda.pcb_PrimitivePolyline.create('', 11, outline, 10, false))
    throw new Error('Could not create board outline');
for (const [x, y, drill, dia] of holes) {
    if (!await eda.pcb_PrimitiveVia.create('', x, y, drill, dia, undefined, null, null, true))
        throw new Error('Could not create mounting hole');
}
for (const [layer, net] of pours) {
    // Native R rectangles start at the upper left and extend downward.
    const poly = eda.pcb_MathPolygon.createPolygon(['R', inset, h-inset, w-2*inset, h-2*inset, 0, 0]);
    const name = 'plane_' + layer;
    if (!await eda.pcb_PrimitivePour.create(net, layer, poly, 'solid', false, name, 0, 10, false))
        throw new Error('Could not create pour on layer ' + layer);
}
"""

_SAVE = """
if (!await eda.pcb_Document.save()) throw new Error('PCB save failed');
return true;
"""


def _default_pours(board: "BoardIRv2") -> dict[int, str]:
    from cpco.pack.clustering import is_ground_net

    grounds = Counter(p.net for c in board.components for p in c.pads if p.net and is_ground_net(p.net))
    if not grounds:
        return {}
    return dict.fromkeys(board.active_copper_layers, grounds.most_common(1)[0][0])


def create_blank_pcb_from_schematic(
    source: str | Path, out_dir: str | Path, *, copper_layers: int = 2,
    board_size_mm: tuple[float, float] | None = None,
    mounting_holes_mm: Sequence[tuple[float, float, float, float]] = (),
    pour_plan: dict[int, str] | None = None,
) -> dict:
    """Import a single schematic (possibly multi-sheet) and create unfilled plane borders.

    Holes are locked, unnetted through vias (x, y, drill, diameter) in mm.
    An empty plan disables pours. Without a recognized ground, no net is invented.
    """
    from coopt_v2.adapters import load_board_v2

    if not isinstance(copper_layers, int) or copper_layers not in range(2, 33, 2):
        raise ValueError("Expected an even copper layer count from 2 to 32")
    inset = 0.35
    if board_size_mm is not None and (len(board_size_mm) != 2 or
                                      not all(math.isfinite(n) and n > 2 * inset for n in board_size_mm)):
        raise ValueError("Board dimensions must be finite and larger than the combined pour insets")
    project = sanitize_schematic_project(source, out_dir)
    cli = LcedaCli()
    with TemporaryDirectory(prefix="cpco-sch-to-pcb-") as folder:
        root = Path(folder)
        with ready_session(cli, project, root, 60, ready_script=_SCHEMATIC_READY) as invoke:
            invoke(f"const layers = {copper_layers};\n" + _IMPORT + _SAVE)
        paths = list((project.parent / "pcb").glob("*.epcb2"))
        if len(paths) != 1:
            raise LcedaCliError("Expected one new PCB after schematic import")
        pcb = paths[0]
        board = load_board_v2(pcb)
        if board.copper_layer_count != copper_layers:
            raise LcedaCliError(f"Unexpected copper stack after import: {board.active_copper_layers}")
        w, h = board_size_mm or auto_board_size_mm(board)
        pours = _default_pours(board) if pour_plan is None else pour_plan
        nets = {p.net for c in board.components for p in c.pads} | {n.name for n in board.nets}
        for layer, net in pours.items():
            if layer not in board.active_copper_layers or not net or net not in nets:
                raise ValueError(f"Unknown pour layer or net: {layer}, {net!r}")
        holes = []
        for x, y, drill, diameter in mounting_holes_mm:
            if not (0 < drill <= diameter and diameter / 2 <= min(x, y, w - x, h - y)
                    and all(math.isfinite(v) for v in (x, y, drill, diameter))):
                raise ValueError("Mounting holes must fit inside the board with 0 < drill <= diameter")
            holes.append([mm_to_mil(v) for v in (x, y, drill, diameter)])
        data = [mm_to_mil(w), mm_to_mil(h), mm_to_mil(inset), holes, list(pours.items())]
        with ready_session(cli, project, root, 60) as invoke:
            invoke(f"const [w, h, inset, holes, pours] = {json.dumps(data)};\n" + _DRAW + _SAVE)

    saved = load_board_v2(pcb)
    planes = {(layer, r.net) for r in saved.geometry_regions if r.feature_role == "pour_intent"
              for layer in r.layer_ids}
    if (not saved.board_outline_bbox or saved.active_copper_layers != board.active_copper_layers
            or not set(pours.items()) <= planes or len(saved.vias) != len(board.vias) + len(holes)):
        raise LcedaCliError("Saved PCB did not retain the requested outline, stack, holes or pours")
    return dict(eprj_path=str(project), pcb_path=str(pcb), board_size_mm=(w, h), copper_layers=copper_layers,
                component_count=len(saved.components), pour_layers=list(pours))
