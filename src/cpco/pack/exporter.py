"""Export an EasyEDA project with a catalog of its reusable modules."""

import json
import re
import shutil
from pathlib import Path
from typing import Any

from cpco.eprj3 import resolve_project_files
from cpco.viz import render_pack_selector_html

from .decompiler import build_selector_payload, decompile_project, markdown_cell
from .models import ExportBundleReport, PackManifest, PackMode, PackSelectionSpec


def export_open_source_bundle(
    project_path: str | Path, out_dir: str | Path, *, selection: PackSelectionSpec | dict | str | Path | None = None,
    module_ids: list[str] | None = None, default_mode: PackMode = "rigid", include_project: bool = True,
    emit_selector: bool = True, llm_client: Any = None,
) -> ExportBundleReport:
    files = resolve_project_files(project_path)
    project_name = files["project_name"]
    out_dir = Path(out_dir)
    project_copy = None
    if include_project:
        source = files["root"].resolve()
        # Use the project index stem for names that cannot be used as a folder.
        folder = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", project_name).rstrip(". ") or files["index_path"].stem
        project_copy = out_dir / "project" / folder
        dest = project_copy.resolve()
        if source == dest or source.is_relative_to(dest):
            raise ValueError("Bundle project copy would overwrite its source")

    packs = decompile_project(project_path, out_dir / "hwpacks", module_ids=module_ids,
                              default_mode=default_mode, selection=selection, llm_client=llm_client)
    if project_copy is not None:
        # Exclude the output directory when exporting inside the source folder.
        exclusion = out_dir.resolve() if out_dir.resolve() != source else (out_dir / "project").resolve()

        def ignore_output(directory, names):
            if Path(directory).resolve() == exclusion.parent:
                return [exclusion.name]
            return ["hwpacks"] if Path(directory).resolve() == source == out_dir.resolve() else []

        shutil.copytree(source, project_copy, dirs_exist_ok=True, ignore=ignore_output)
    entries = []
    catalog = [f"# {project_name} 硬件模块目录", "", "可在 OSHWHub 或 GitHub 分享此导出包。",
               "", "| 模块 | 分类 | 模式 | 器件 | 目录 |", "| --- | --- | --- | --- | --- |"]
    for pack in packs:
        manifest = PackManifest.model_validate_json((pack / "manifest.json").read_text(encoding="utf-8"))
        path = pack.relative_to(out_dir).as_posix()
        entries.append(manifest.model_dump(mode="json", include={"pack_id", "display_name", "category", "description",
                                                                   "default_mode", "members", "ports"}) | {"path": path})
        catalog.append("| " + " | ".join(map(markdown_cell, (
            manifest.display_name, manifest.category, manifest.default_mode, ", ".join(manifest.members),
            f"[{manifest.pack_id}]({path}/PACK_README.md)",
        ))) + " |")
    catalog.extend(["", "## 快速安装", "", "```sh"])
    catalog.extend(f"cpco pack-install <target.eprj3> ./{entry['path']} --mode {entry['default_mode']}" for entry in entries)
    catalog.extend(["```", ""])
    index_file = out_dir / "HWPACK_INDEX.json"
    index_file.write_text(json.dumps({
        "schema_version": "1.0", "source_project": project_name, "packs": entries,
        "project_path": (project_copy / files["index_path"].name).relative_to(out_dir).as_posix() if project_copy else None,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    catalog_file = out_dir / "HWPACK_CATALOG.md"
    catalog_file.write_text("\n".join(catalog), encoding="utf-8")
    selector = out_dir / "selector.html" if emit_selector else None
    if selector is not None:
        render_pack_selector_html(build_selector_payload(project_path), output_path=selector)
    return ExportBundleReport(source_project=project_name, output_dir=str(out_dir), exported_packs=entries,
                              index_file=str(index_file), catalog_file=str(catalog_file),
                              project_copy_dir=str(project_copy) if project_copy else None,
                              selector_html=str(selector) if selector else None)
