"""Native library, schematic and physical stack metadata across both board IRs."""

from math import dist
from pathlib import Path

import pytest

from coopt_v2.adapters import load_board_v2
from coopt_v2.protocol import BoardIRv2, Contractv2, PlacementPlanV2, RoutingRequestV2, RoutingResultV2
from coopt_v2.router import RustRoutingEngineV2
from cpco.eprj3 import load_board, resolve_project_files
from cpco.ir import BoardIR


BOARDS = Path(__file__).resolve().parents[1] / "benchmarks/boards"
IMU = BOARDS / "BoardC_IMU_4L/BoardC_IMU_4L.eprj3"
MCU = BOARDS / "BoardB_MCU_Base/BoardB_MCU_Base.eprj3"


@pytest.fixture(scope="module")
def imu():
    return load_board_v2(IMU)


@pytest.mark.parametrize("name,count", [
    ("BoardA_USB_Power", 12), ("BoardB_MCU_Base", 11), ("BoardC_IMU_4L", 61),
])
def test_native_metadata_and_pin_identity(name, count):
    project = BOARDS / name / f"{name}.eprj3"
    legacy, board = load_board(project), load_board_v2(project)
    assert len(board.components) == len(legacy.components) == count
    assert board.sheet_titles == legacy.schematic.sheet_titles
    assert board.schematic_text_notes == [n.model_dump() for n in legacy.schematic.text_notes]
    assert board.pin_net_identity() == sorted(
        (c.id, c.designator, p.pad_number, p.net) for c in legacy.components for p in c.pads
    )
    parts = {c.id: c for c in legacy.components}
    for c in board.components:
        original = parts[c.id]
        assert c.symbol_title and c.pads
        for field in ("symbol_title", "tags", "lcsc_part", "lcsc_part_name", "manufacturer_part",
                      "manufacturer", "description", "sch_sheet_title", "metadata_unknowns"):
            assert getattr(c, field) == getattr(original, field)
        for p, old in zip(c.pads, original.pads, strict=True):
            assert p.pin_name.strip() and p.pin_name_source in ("sch_symbol", "pcb_symbol"), (c.designator, p)
            assert (p.pad_number, p.pin_name, p.pin_type, p.pin_name_source) == (
                old.pad_number, old.pin_name, old.pin_type, old.pin_name_source)


def test_twin_ldos_use_native_sheet_coordinates(imu):
    files = resolve_project_files(IMU)
    sheet, = files["sheet_paths"]
    assert files["sheet_labels"][sheet] == "Schematic1/P1"
    parts = {c.designator: c for c in imu.components}
    positions = set()
    for ref, label in (("U2", "传感器电源"), ("U4", "MCU电源")):
        c = parts[ref]
        assert c.manufacturer_part == "TPS7A2033PDBVR"
        assert {p.pad_number: p.pin_name for p in c.pads} == {
            "1": "IN", "2": "GND", "3": "EN", "4": "NC", "5": "OUT"}
        assert all(p.pin_name_source == "sch_symbol" and p.pin_type == "Undefined" for p in c.pads)
        assert c.sch_sheet_title == imu.sheet_titles[c.sch_sheet] == "Schematic1/P1"
        position = (c.sch_x, c.sch_y)
        positions.add(position)
        notes = [n for n in imu.schematic_text_notes if n["sheet"] == c.sch_sheet]
        nearest = min(notes, key=lambda n: dist(position, (n["x"], n["y"])))
        assert (nearest["text"], nearest["sheet_title"]) == (label, c.sch_sheet_title)
    assert len(positions) == 2


@pytest.mark.parametrize("ref,part,lcsc,tag,pins", [
    ("U1", "LSM6DSOTR", "C2655100", "传感器", {"4": "INT1", "5": "VDDIO"}),
    ("U6", "LSM6DSOTR", "C2655100", "传感器", {"4": "INT1", "5": "VDDIO"}),
    ("U5", "MMC5983MA", "C404329", "磁传感器", {"4": "SPI_CS", "5": "SPI_SDO", "13": "VDDIO"}),
])
def test_sensor_metadata(imu, ref, part, lcsc, tag, pins):
    c = next(c for c in imu.components if c.designator == ref)
    assert c.symbol_title == c.manufacturer_part == part
    assert c.lcsc_part == lcsc and tag in c.tags
    assert c.lcsc_part_name and c.manufacturer and c.description
    assert pins.items() <= {p.pad_number: p.pin_name for p in c.pads}.items()


def test_physical_stack_is_raw_and_ordered(imu):
    rows = imu.layer_phys_raw
    assert [r.layer_id for r in rows] == [3, 7, 5, 1, 361, 15, 362, 16, 363, 2, 6, 8, 4]
    assert [r.z_index for r in rows] == sorted(r.z_index for r in rows)
    for role, ids in {"copper": [1, 15, 16, 2], "dielectric": [361, 362, 363],
                      "solder_mask": [5, 6], "silkscreen": [3, 4], "paste": [7, 8]}.items():
        assert [r.layer_id for r in rows if r.layer_role == role] == ids
    by_id = {r.layer_id: r for r in rows}
    for lid, thickness in [(361, 8.283), (362, 41.929), (363, 8.283)]:
        r = by_id[lid]
        assert r.permittivity_raw == r.loss_tangent_raw == 0
        assert r.confidence != "confirmed"
        assert {"permittivity_missing_or_zero", "impedance_unverified"} <= set(r.unknowns)
        assert (r.thickness_raw, r.thickness_unit, r.thickness_mm) == (thickness, "mil", round(thickness * .0254, 6))
    assert {s.layer_id for s in imu.layer_stack} == {1, 15, 16, 2}
    for spec in imu.layer_stack:
        r = by_id[spec.layer_id]
        assert spec.stackup_confidence == r.confidence == "confirmed"
        assert spec.material == r.material and r.material
        assert spec.permittivity_raw == r.permittivity_raw == 0
        assert spec.thickness_unit == r.thickness_unit == "mil"
        assert spec.thickness_raw == r.thickness_raw == (1.378 if spec.layer_id in (1, 2) else .598)
        assert spec.thickness_mm == r.thickness_mm == round(r.thickness_raw * .0254, 6)
    for lid in (5, 6):
        r = by_id[lid]
        assert (r.thickness_raw, r.thickness_unit, r.thickness_mm, r.confidence) == (0, "unknown", None, "unverified")


def test_standalone_embedded_library(imu):
    pcb = IMU.parent / "pcb/PCB1.epcb2"
    legacy, board = load_board(pcb), load_board_v2(pcb)
    assert not board.sheet_titles and not board.schematic_text_notes
    assert board.layer_phys_raw == imu.layer_phys_raw
    assert board.pin_net_identity() == imu.pin_net_identity()
    for source in (legacy, board):
        sensor = next(c for c in source.components if c.designator == "U1")
        assert sensor.lcsc_part == "C2655100" and "传感器" in sensor.tags
        assert sensor.symbol_title == sensor.manufacturer_part == "LSM6DSOTR"
        assert {p.pad_number: p.pin_name for p in sensor.pads}["4"] == "INT1"
        assert all(p.pin_name and p.pin_name_source == "pcb_symbol" for c in source.components for p in c.pads)


def test_pre_metadata_payloads_keep_defaults_and_duplicate_pads():
    parts = [{"id": "part", "designator": "X", "pads": [
        {"pad_number": "1", "net": "signal"}, {"pad_number": "1", "net": "signal"}, {"pad_number": ""},
    ]}]
    legacy = BoardIR.model_validate({"project_name": "legacy", "components": parts})
    board = BoardIRv2.model_validate({
        "schema_version": "2.0", "components": parts,
        "layer_stack": [{"layer_id": 1, "z_index": 0, "native_layer_type": "TOP", "side": "OUTER_TOP"}],
    })
    for c in (legacy.components[0], board.components[0]):
        assert not c.tags and not c.metadata_unknowns and not c.sch_sheet_title
        assert all((p.pin_name, p.pin_type, p.pin_name_source) == ("", "", "") for p in c.pads)
    assert not legacy.schematic.sheet_titles and not legacy.schematic.text_notes
    assert not board.layer_phys_raw and not board.sheet_titles and not board.schematic_text_notes
    assert board.layer_stack[0].stackup_confidence == "unverified"
    assert board.pin_net_identity() == [("part", "X", "", "")] + [("part", "X", "1", "signal")] * 2


def test_metadata_spi_roundtrip_and_rust_route():
    board = load_board_v2(MCU)
    assert board.layer_phys_raw and any(c.tags for c in board.components)
    restored = BoardIRv2.model_validate_json(board.model_dump_json())
    assert restored.pin_net_identity() == board.pin_net_identity()
    assert restored.layer_phys_raw == board.layer_phys_raw
    output = RustRoutingEngineV2().route(RoutingRequestV2(
        board=restored, placement=PlacementPlanV2.from_board(restored), contract=Contractv2(), time_budget_s=1))
    assert isinstance(output.result, RoutingResultV2)


def test_multi_unit_symbol_and_partial_metadata(tmp_path):
    import json

    def record(kind, key, **payload):
        return json.dumps({"type": kind, "id": key}) + "||" + json.dumps(payload) + "|\n"

    index = tmp_path / "parts.eprj3"
    index.write_text("{}", encoding="utf-8")
    pcb = tmp_path / "pcb" / "parts.epcb2"
    sheet = tmp_path / "sch" / "Main" / "Units.esch2"
    pcb.parent.mkdir()
    sheet.parent.mkdir(parents=True)
    pcb.write_text(
        record("DOCHEAD", "sym", docType="SYMBOL", uuid="sym")
        + record("PIN", "p", attrs={"Pin Number": "5", "Pin Name": "REF", "Pin Type": "Input"})
        + record("DOCHEAD", "foot", docType="FOOTPRINT", uuid="foot")
        + "".join(record("PAD", f"pad{i}", num=n) for i, n in enumerate(["1", "2", "3", "4", "", "5"]))
        + record("DOCHEAD", "pcb", docType="PCB")
        + record("COMPONENT", "part", attrs={"Designator": "X", "Footprint": "foot"}),
        encoding="utf-8",
    )
    symbol = record("DOCHEAD", "sym", docType="SYMBOL", uuid="sym")
    for unit, number, name in [("A", "1", "IN"), ("B", "2", "OUT"), ("C", "1", "unused"),
                               ("A", "3", "P"), ("B", "3", "Q")]:
        symbol += record("PIN", unit + number, partId=unit, attrs={"Pin Number": number, "Pin Name": name})
    sheet.write_text(
        symbol
        + record("DOCHEAD", "dev", docType="DEVICE", uuid="dev")
        + record("META", "meta", tags=["dual"], attributes={"Symbol": "sym", "Supplier Part": "C123"})
        + record("DOCHEAD", "page", docType="SCH_PAGE", uuid="page")
        + "".join(record("COMPONENT", unit, partId=unit, x=i, y=0,
                         attrs={"Designator": "X", "Device": "dev"}) for i, unit in enumerate("AB"))
        + record("STRING", "note", text="  section  ", x=0, y=1)
        + record("TEXT", "empty", value=" ", x=0, y=0)
        + record("TEXT", "bad", value="ignore", x="NaN", y=1),
        encoding="utf-8",
    )

    board = load_board(index)
    assert board.schematic.sheet_titles == {"page": "Main/Units"}
    assert [note.text for note in board.schematic.text_notes] == ["section"]
    part, = board.components
    assert part.tags == ["dual"] and part.lcsc_part == "C123"
    assert (part.sch_x, part.sch_y) == (0, 0)
    assert [p.pin_name for p in part.pads] == ["IN", "OUT", "", "", "", "REF"]
    assert [p.pin_name_source for p in part.pads] == ["sch_symbol"] * 2 + ["unmapped"] * 3 + ["pcb_symbol"]
    assert part.pads[-1].pin_type == "Input"
    assert set(part.metadata_unknowns) == {"ambiguous_pin_names:3", "unmapped_pin_names:3,4"}
