"""Decompile packs, install three instances, and export the co-optimized project."""

from pathlib import Path
from typing import Any

from cpco.eprj3 import RecordStream, load_board, resolve_project_files
from cpco.ir import ConstraintContract
from cpco.orchestrator import run_coopt_project
from cpco.pack import decompile_project, discover_modules, export_open_source_bundle, install_pack
from cpco.pack.models import LayoutTemplate, PackManifest, PackSelectionItem, PackSelectionSpec

from ._common import (
    BOARD_A, BOARD_B, copy_project, pcb_pin_nets, project, run_cli, validate_streams,
    validation_enabled, validation_errors,
)


def run(out_dir: Path, *, validate: bool = True) -> dict[str, Any]:
    validate = validation_enabled(validate)
    packs = decompile_project(project(BOARD_A), out_dir / "decompiled")
    assert len(packs) >= 2
    validate_streams([pack / "slice.esch2" for pack in packs], enabled=validate)
    usb_pack, = (pack for pack in packs if pack.name.startswith("usb-uart-"))
    power_pack, = (pack for pack in packs if pack.name.startswith("power-ldo-"))

    target = copy_project(BOARD_B, out_dir / "target_board")
    initial = load_board(target)
    contract_path = target.parent / "cpco_constraints.json"
    # Initialize the copied board's contract so a previous run cannot contribute groups.
    contract_path.write_text(ConstraintContract().model_dump_json(indent=2), encoding="utf-8")
    uart_nets = {name: name for name in ("USART1_RX", "USART1_TX")}
    first = install_pack(target, usb_pack, mode="rigid", anchor_mm=(28, 7), net_map=uart_nets)
    second = install_pack(target, power_pack, mode="rigid", anchor_mm=(42, 13))
    third = install_pack(target, power_pack, mode="elastic", anchor_mm=(34, 29),
                         net_map={"3V3_SENS": "3V3_AUX"})
    installed = load_board(target)

    refs = {comp.designator for comp in initial.components}
    expected_pins = pcb_pin_nets(initial)
    for pack, installation in ((usb_pack, first), (power_pack, second), (power_pack, third)):
        added = set(installation.designator_map.values())
        assert len(added) == len(installation.designator_map) and refs.isdisjoint(added)
        assert installation.inserted_sch_components == installation.inserted_pcb_components == len(added)
        refs.update(added)
        layout = LayoutTemplate.model_validate_json((pack / "layout_template.json").read_bytes())
        for item in layout.components:
            ref = installation.designator_map[item.designator]
            expected_pins.update({(ref, pad.pad_id, pad.pad_number): installation.net_map.get(pad.net, pad.net)
                                  for pad in item.pads})
    assert len(installed.components) == len(refs) and {comp.designator for comp in installed.components} == refs
    assert set(installed.schematic.designators) == refs
    assert pcb_pin_nets(installed) == expected_pins
    for net in uart_nets:
        assert {"U3", first.designator_map["U9"]} <= {
            ref for (ref, _, _), pin_net in expected_pins.items() if pin_net == net
        }
    assert second.net_map["3V3_SENS"] == "3V3_SENS" and third.net_map["3V3_SENS"] == "3V3_AUX"
    power_manifest = PackManifest.model_validate_json((power_pack / "manifest.json").read_bytes())
    assert power_manifest.internal_nets, "Power pack has no internal nets to scope"
    schematic = RecordStream.load(first.sch_file)
    page = next(schematic.sections("SCH_PAGE"))
    schematic_nets = {record.payload.get("value") for record in schematic.active_records(page.doc_index)
                      if record.kind == "ATTR" and record.payload.get("key") in {"NET", "Global Net Name"}}
    for net in power_manifest.internal_nets:
        mapped = (second.net_map[net], third.net_map[net])
        assert len({net, *mapped}) == 3 and all(name.startswith("$CPCO_") for name in mapped)
        assert set(mapped) <= schematic_nets

    contract = ConstraintContract.model_validate_json(contract_path.read_bytes())
    assert contract.preserve_schematic_pins
    assert {group.pack_id: group.mode for group in contract.module_groups} == {
        first.instance_id: "rigid", second.instance_id: "rigid", third.instance_id: "elastic",
    }
    files = resolve_project_files(target)
    validate_streams([*files["sheet_paths"], files["pcb_path"]], enabled=validate)
    report = run_coopt_project(target, out_dir=out_dir / "coopt", write_back=True, run_validate=validate)
    optimized = load_board(target)
    assert pcb_pin_nets(optimized) == expected_pins

    selection = PackSelectionSpec(project_name=optimized.project_name, modules=[
        PackSelectionItem(pack_id=module.pack_id, mode=module.default_mode) for module in discover_modules(optimized)
    ])
    selection_path = out_dir / "pack_selection.json"
    selection_path.write_text(selection.model_dump_json(indent=2), encoding="utf-8")
    bundle = export_open_source_bundle(target, out_dir / "release", selection=selection_path)
    assert bundle.project_copy_dir
    exported = resolve_project_files(Path(bundle.project_copy_dir) / target.name)
    assert exported["pcb_path"].read_bytes() == files["pcb_path"].read_bytes()
    assert bundle.selector_html and Path(bundle.selector_html).is_file()
    assert Path(bundle.index_file).is_file() and Path(bundle.catalog_file).is_file()
    assert bundle.exported_packs and all(
        (Path(bundle.output_dir) / entry["path"] / "manifest.json").is_file() for entry in bundle.exported_packs
    )
    return {
        "decompiled_packs": [pack.name for pack in packs],
        "installs": [entry.model_dump(mode="json") for entry in (first, second, third)],
        "installed_component_count": len(installed.components),
        "validation_errors": validation_errors(report.validation_summary, enabled=validate),
        "bundle_dir": bundle.output_dir,
        "exported_packs": len(bundle.exported_packs),
    }


if __name__ == "__main__":
    run_cli(run, __doc__, "case2")
