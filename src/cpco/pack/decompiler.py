"""Write reusable hardware packs and module-selector data."""

import json
from pathlib import Path
from typing import Any

from cpco.eprj3 import RecordStream, load_board, resolve_project_files
from cpco.ir import ConstraintContract

from .clustering import discover_modules, rebuild_module
from .models import LayoutTemplate, ModuleCandidate, PackManifest, PackMode, PackSelectionSpec
from .slicer import build_layout_template, build_schematic_slice

PACK_FILES = {
    "manifest": "manifest.json", "schematic": "slice.esch2", "layout_template": "layout_template.json",
    "constraints": "constraints.json", "readme": "PACK_README.md",
}


def markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def render_pack_readme(manifest: PackManifest, constraints: ConstraintContract, layout: LayoutTemplate) -> str:
    lines = [
        f"# {manifest.display_name}", "", f"- 模块 ID `{manifest.pack_id}`", f"- 分类 {manifest.category}",
        f"- 来源项目 {manifest.source_project}", f"- 默认安装模式 `{manifest.default_mode}`", "",
        "## 功能简介与适用说明", "", manifest.description, "",
        "导入前请核对供电电压和信号接口。可通过 `--net-map 原网络=目标网络` 连接目标项目中的对应网络。",
        "", "## 对外电气端口", "", "| 网络名 | 角色 | 方向 | 连接器件 |", "| --- | --- | --- | --- |",
    ]
    for port in manifest.ports:
        cells = (port.net, port.role, port.direction, ", ".join(port.connected_members))
        lines.append("| " + " | ".join(map(markdown_cell, cells)) + " |")
    lines.extend(["", "## BOM 清单", "", "| 位号 | 型号/参数 | 封装 | 角色 |", "| --- | --- | --- | --- |"])
    for part in manifest.bom:
        cells = (part.designator, part.value or part.device_title, part.package, part.role)
        lines.append("| " + " | ".join(map(markdown_cell, cells)) + " |")
    lines.extend([
        "", "## 物理布局与约束契约", "",
        f"以 `{layout.anchor_ref}` 为锚点。`rigid` 模式保留 {len(layout.components)} 个器件的相对位置与角度。",
        "相对偏移与坐标单位见 `layout_template.json`。", "",
    ])
    lines.extend(f"- 去耦 `{c.cap_ref}` → `{c.target_ic}`，`{c.power_net}`，最大距离 {c.max_dist_mm:g} mm。"
                 for c in constraints.decoupling)
    for pair in constraints.diff_pairs:
        flow = " → ".join(pair.flow_chain) or "按端口连接"
        lines.append(f"- 差分 `{pair.positive_net}` / `{pair.negative_net}`，{flow}，"
                     f"线宽 {pair.width_mm:g} mm，线距 {pair.gap_mm:g} mm，最多 {pair.max_vias} 个过孔。")
    lines.extend(f"- 板边锁 `{lock.comp_ref}`，{lock.edge or 'ANY'}。"
                 for lock in constraints.spatial_locks if lock.lock_type == "board_edge")
    lines.extend(f"- 网络类 `{rule.name}`，{', '.join(rule.nets)}，"
                 f"线宽 {rule.width_mm:g} mm，间距 {rule.clearance_mm:g} mm。" for rule in constraints.net_classes)
    lines.extend(["", "## 一键装包", "", "```sh",
                  f"cpco pack-install <target.eprj3> ./{manifest.pack_id}.hwpack --mode rigid", "```", ""])
    return "\n".join(lines)


def _selected_candidates(board, module_ids, selection, default_mode):
    candidates = discover_modules(board)
    by_id = {candidate.pack_id: candidate for candidate in candidates}
    ids = set(module_ids) if module_ids is not None else set(by_id)
    if missing := ids - by_id.keys():
        raise ValueError(f"Unknown pack IDs: {', '.join(sorted(missing))}")
    if isinstance(selection, (str, Path)):
        selection = PackSelectionSpec.model_validate_json(Path(selection).read_text(encoding="utf-8-sig"))
    elif selection is not None:
        selection = PackSelectionSpec.model_validate(selection)
    if selection is None:
        return [(candidate, default_mode) for candidate in candidates if candidate.pack_id in ids]
    entries = {item.pack_id: item for item in selection.modules}
    if len(entries) != len(selection.modules):
        raise ValueError("Selection contains duplicate pack IDs")
    if missing := entries.keys() - by_id.keys():
        raise ValueError(f"Unknown selected pack IDs: {', '.join(sorted(missing))}")
    selected = []
    for candidate in candidates:
        item = entries.get(candidate.pack_id)
        if item is None or not item.selected or candidate.pack_id not in ids:
            continue
        if item.members is not None:
            candidate = rebuild_module(board, candidate, item.members)
        updates = {key: getattr(item, key) for key in ("display_name", "description") if getattr(item, key) is not None}
        selected.append((candidate.model_copy(update=updates), item.mode))
    return selected


def _enrich(manifest: PackManifest, llm_client: Any) -> None:
    if llm_client is None or not llm_client.is_configured():
        return
    try:
        data, _ = llm_client.chat_json(
            "Return a JSON object with display_name and description in Chinese. Use only facts provided.",
            manifest.model_dump_json(),
        )
        for key in ("display_name", "description"):
            if isinstance(value := data.get(key), str) and value.strip():
                setattr(manifest, key, value.strip())
    except (OSError, ValueError, TypeError, RuntimeError):
        return  # Pack export still works when optional metadata enrichment fails.


def decompile_project(
    project_path: str | Path, out_dir: str | Path, *, module_ids: list[str] | None = None,
    default_mode: PackMode = "rigid", selection: PackSelectionSpec | dict | str | Path | None = None,
    llm_client: Any = None,
) -> list[Path]:
    if default_mode not in {"rigid", "elastic"}:
        raise ValueError(f"Unknown pack mode: {default_mode}")
    files = resolve_project_files(project_path)
    board = load_board(project_path)
    selected = _selected_candidates(board, module_ids, selection, default_mode)
    sch_streams = [RecordStream.load(path) for path in files["sheet_paths"]]
    pcb_stream = RecordStream.load(files["pcb_path"])
    pin_nets = {(comp.designator, pad.pad_number): pad.net for comp in board.components for pad in comp.pads if pad.net}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs = []
    for candidate, mode in selected:
        layout = build_layout_template(board, pcb_stream, candidate)
        constraints = candidate.constraints.model_copy(deep=True)
        constraints.preserve_schematic_pins = True
        for group in constraints.module_groups:
            group.mode = mode
        manifest = PackManifest(
            **candidate.model_dump(include={"pack_id", "display_name", "category", "description", "members",
                                            "core_members", "ports", "internal_nets", "bom"}),
            source_project=board.project_name, default_mode=mode, files=PACK_FILES, tags=[candidate.category],
        )
        _enrich(manifest, llm_client)
        library_refs = [ref for comp in layout.components for ref in (comp.footprint_uuid, comp.device_uuid) if ref]
        slice_stream = build_schematic_slice(sch_streams, set(candidate.members), manifest.display_name,
                                             _pcb_stream=pcb_stream, _pin_nets=pin_nets, _pcb_library_refs=library_refs)
        directory = out_dir / f"{candidate.pack_id}.hwpack"
        directory.mkdir(exist_ok=True)
        slice_stream.save(directory / PACK_FILES["schematic"])
        for key, model in (("manifest", manifest), ("layout_template", layout), ("constraints", constraints)):
            (directory / PACK_FILES[key]).write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (directory / PACK_FILES["readme"]).write_text(render_pack_readme(manifest, constraints, layout), encoding="utf-8")
        packs.append(directory)
    return packs


def build_selector_payload(project_path: str | Path) -> dict[str, Any]:
    board = load_board(project_path)
    candidates: list[ModuleCandidate] = discover_modules(board)
    membership = {ref: candidate.pack_id for candidate in candidates for ref in candidate.members}
    data = board.model_dump(mode="json", include={"project_name", "project_path", "copper_layer_count",
                                                  "board_outline_bbox", "keepouts", "diff_pairs"})
    return data | {
        "schema_version": "1.0",
        "components": [comp.model_dump(mode="json") | {"module_id": membership.get(comp.designator)}
                       for comp in board.components],
        "modules": [candidate.model_dump(mode="json") for candidate in candidates],
    }
