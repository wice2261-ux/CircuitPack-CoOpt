from pathlib import Path

import pytest

from cpco.eprj3 import load_board
from cpco.ir import BBox2D, BoardIR, ComponentInstance, DiffPairDef, PadInstance
from cpco.pack.clustering import classify_component, discover_modules, make_decoupling, rebuild_module
from cpco.pack.models import PackManifest, PackPort, PackSelectionSpec


IMU_PROJECT = Path(__file__).resolve().parents[1] / "work_temp/cli-probe/imu_out/IMU/IMU.eprj3"


def _part(ref, title, x, y, *nets, **fields):
    return ComponentInstance(id=ref, designator=ref, device_title=title, x_mm=x, y_mm=y, pads=[
        PadInstance(pad_number=str(i), net=net) for i, net in enumerate(nets, 1)
    ], **fields)


def _module_map(modules):
    return {ref: module for module in modules for ref in module.members}


def test_power_profile_uses_board_rules_and_survives_both_v2_conversion_paths():
    from coopt_v2.adapters.resolve import resolve_contract_v2
    from cpco.engines.coopt_v2_bridge import board_v1_to_v2, contract_v1_to_v2
    from cpco.ir import TrackSegment
    from cpco.orchestrator.coopt import derive_default_contract

    part = _part("A", "", 0, 0, "VDD", "other", "VDD", angle_deg=45)
    for pad, x in zip(part.pads, (0, .36, -.36)):
        pad.rel_x_mm = x
        pad.width_mm = pad.height_mm = .34
    board = BoardIR(project_name="entry", components=[part], default_track_width_mm=.16,
                    default_clearance_mm=.09)
    part.pads[1].layer_id = 2
    rule, = derive_default_contract(board).net_classes
    assert rule.width_mm == .32 and rule.clearance_mm == .09 and rule.width_profile is None
    part.pads[1].layer_id = 11
    board.tracks.append(TrackSegment(id="run", layer_id=1, net="VDD", width_mm=.24,
                                     start_x_mm=0, start_y_mm=0, end_x_mm=0, end_y_mm=5))
    contract = derive_default_contract(board)
    rule, = contract.net_classes
    profile = rule.width_profile
    assert profile.nominal_width_mm == rule.width_mm == .24
    neck = profile.neck_down
    assert neck.min_width_mm == .16 and neck.min_clearance_mm == .09
    assert neck.scope == "pad_entry" and neck.max_length_mm == 1.25
    profile.provenance, neck.provenance = "trunk", "entry"
    converted = board_v1_to_v2(board)
    assert (converted.default_track_width_mm, converted.default_clearance_mm) == (.16, .09)
    for result in (contract_v1_to_v2(converted, contract), resolve_contract_v2(converted, contract)[0]):
        assert result.net_classes[0].width_profile.model_dump() == profile.model_dump()


def test_discovery_partitions_synthetic_board_by_connectivity_and_geometry():
    parts = [
        _part("J9", "TYPE-C", 0, 8, "LINK_P", "LINK_N", "$1N91", "GND"),
        _part("D8", "TVS", 2, 8, "LINK_P", "LINK_N", "GND"),
        _part("U5", "FT232", 4, 8, "LINK_P", "LINK_N", "5V_IN", "GND"),
        _part("R22", "5.1K", 2, 10, "$1N91", "GND"),
        _part("U21", "LDO A", 14, 20, "5V_IN", "1V8_OUT", "GND", group_id="one"),
        _part("U22", "LDO B", 10, 20, "5V_IN", "3V3_OUT", "GND", group_id="two"),
        _part("C21", "100nF", 10.2, 21, "5V_IN", "GND", group_id="one"),
        _part("C22", "100nF", 10.2, 21.5, "3V3_OUT", "GND"),
        _part("LED2", "LED", 15, 19, "$1N36", "GND"),
        _part("R23", "1K", 15, 18, "$1N36", "1V8_OUT"),
        _part("U30", "STM32", 13, 5, "NRST", "SWDIO", "CLK_IN", "SENSE_CS", "I2C2_SDA"),
        _part("Y1", "10MHz", 12, 5, "CLK_IN", "3V3_OUT", "GND"),
        _part("SW2", "Button", 13, 4, "NRST", "GND"),
        _part("J4", "Debug header", 15, 3, "SWDIO", "GND"),
        _part("U31", "BMP123", 17, 12, "3V3_OUT", "GND", "SENSE_CS", "I2C2_SDA"),
        _part("R88", "4.7K", 17.5, 12, "SENSE_CS", "3V3_OUT"),
        _part("R89", "4.7K", 18, 12.5, "I2C2_SDA", "3V3_OUT"),
        _part("H8", "Header", 14, 9, "I2C2_SDA", "GND"),
        _part("H9", "Header", 15, 10, "I2C2_SDA", "GND"),
        _part("R90", "10K", 17, 18, "GND", "$1N92", layer="BOTTOM"),
        _part("R91", "10K", 17, 17, "$1N92", "3V3_OUT"),
    ]
    board = BoardIR(project_name="Test", components=parts, board_outline_bbox=BBox2D(
        min_x_mm=0, min_y_mm=0, max_x_mm=30, max_y_mm=25,
    ), diff_pairs=[DiffPairDef(name="LINK", positive_net="LINK_P", negative_net="LINK_N")])
    modules = discover_modules(board)
    assert modules == discover_modules(board.model_copy(update={"components": list(reversed(parts))}))
    by_ref = _module_map(modules)
    assert len(by_ref) == sum(len(module.members) for module in modules) == len(parts)
    usb = by_ref["J9"]
    assert usb.members == ["D8", "J9", "R22", "U5"]
    assert usb.core_members == ["J9", "D8", "U5"]
    assert usb.internal_nets == ["$1N91", "LINK_N", "LINK_P"]
    group, = usb.constraints.module_groups
    assert group.mode == usb.default_mode == "rigid"
    assert group.allow_edge_fallback_elastic and group.edge_fallback_tolerance_mm == 2.0
    assert group.template_offsets_mm["R22"] == (2, 2, 0)
    pair, = usb.constraints.diff_pairs
    assert (pair.flow_chain, pair.width_mm, pair.gap_mm, pair.max_vias) == (["J9", "D8", "U5"], .15, .15, 2)
    lock, = usb.constraints.spatial_locks
    assert (lock.comp_ref, lock.lock_type, lock.edge) == ("J9", "board_edge", "LEFT")
    assert usb.constraints.layer_policy.policy == "prefer_top"
    assert {net_class.name: net_class.nets for net_class in usb.constraints.net_classes} == {
        "power": ["5V_IN", "GND"], "differential": ["LINK_N", "LINK_P"],
    }
    differential = next(rule for rule in usb.constraints.net_classes if rule.name == "differential")
    assert differential.width_mm == board.default_track_width_mm
    assert differential.clearance_mm == board.default_clearance_mm

    first, second = by_ref["U21"], by_ref["U22"]
    assert first != second
    assert {"C21", "LED2", "R23"} <= set(first.members)
    assert "C22" in second.members
    assert {port.net: port.role for port in first.ports}["1V8_OUT"] == "power_out"
    assert {port.net: port.role for port in second.ports}["5V_IN"] == "power_in"
    decoupling, = first.constraints.decoupling
    assert (decoupling.cap_ref, decoupling.target_ic, decoupling.target_pin) == ("C21", "U21", "1")
    assert decoupling.max_dist_mm == 4.43
    assert {"J4", "SW2", "Y1"} <= set(by_ref["U30"].members)
    assert {"R88", "R89"} <= set(by_ref["U31"].members)
    assert by_ref["R90"].members == ["R90", "R91"]
    assert by_ref["R90"].constraints.layer_policy.policy == "both"

    smaller = rebuild_module(board, usb, ["J9", "R22"])
    assert smaller.pack_id == usb.pack_id
    assert smaller.members == ["J9", "R22"]
    assert smaller.internal_nets == ["$1N91"]
    assert {"LINK_N", "LINK_P"} <= {port.net for port in smaller.ports}
    assert smaller.constraints.diff_pairs == []
    with pytest.raises(ValueError, match="U404"):
        rebuild_module(board, usb, ["U404"])


def test_decoupling_uses_nearest_transformed_power_pad():
    cap = _part("C1", "100nF", 0, 1, "VDD", "GND")
    chip = ComponentInstance(id="ic", designator="U1", angle_deg=90, layer="BOTTOM", pads=[
        PadInstance(pad_number="1", net="VDD", rel_x_mm=1),
        PadInstance(pad_number="2", net="VDD", rel_x_mm=-1),
        PadInstance(pad_number="3", net="GND"),
    ])
    constraint = make_decoupling(cap, chip, "VDD")
    assert (constraint.target_pin, constraint.max_dist_mm) == ("2", 2.5)
    fallback = make_decoupling(cap, chip, "VDDIO")
    assert (fallback.target_pin, fallback.max_dist_mm) == ("", 2.5)


@pytest.mark.parametrize(("ref", "title", "nets", "role"), [
    ("D9", "Diode", ["USB_DP", "GND"], "ESD"),
    ("D1", "Rectifier", ["VDD", "GND"], "DIODE"),
    ("D2", "RGB LED", ["VDD", "GND"], "LED"),
    ("U1", "Unknown", ["VIN", "3V0", "AGND"], "POWER_REGULATOR"),
    ("U2", "IC", [f"IO{i}" for i in range(20)], "MCU"),
    ("U3", "IC", ["DATA", "AGND"], "IC"),
    ("U4", "CH343", [], "USB_BRIDGE"),
    ("U5", "ADXL345", [], "SENSOR"),
    ("U6", "OSC-SMD_4P", [], "OSCILLATOR"),
    ("FB1", "Ferrite", [], "INDUCTOR"),
    ("Q1", "MOSFET", ["G", "S", "D"], "TRANSISTOR"),
])
def test_classify_component(ref, title, nets, role):
    assert classify_component(_part(ref, title, 0, 0, *nets)) == role


def test_pack_model_defaults_are_independent():
    manifest = PackManifest(pack_id="demo", display_name="Demo", category="sensor", description="",
                            source_project="Board", members=["U1"])
    port = PackPort(net="IRQ", role="control")
    manifest.ports.append(port)
    assert manifest.default_mode == "rigid"
    assert port.direction == "bidi"
    assert PackManifest.model_validate_json(manifest.model_dump_json()) == manifest
    spec = PackSelectionSpec()
    spec.modules.append(PackSelectionSpec.model_validate({"modules": [{"pack_id": "demo"}]}).modules[0])
    assert spec.modules[0].mode == "rigid"
    assert PackSelectionSpec().modules == []


@pytest.mark.skipif(not IMU_PROJECT.is_file(), reason="local IMU reference project is unavailable")
def test_discover_real_imu_modules():
    board = load_board(IMU_PROJECT)
    modules = discover_modules(board)
    by_ref = _module_map(modules)
    assert len(by_ref) == sum(len(module.members) for module in modules) == 61
    assert all(module.constraints.preserve_schematic_pins for module in modules)
    usb = by_ref["USB1"]
    assert usb.pack_id.startswith("usb-uart-")
    assert {"USB1", "D1", "R1", "R4", "U9", "C22"} <= set(usb.members)
    assert {"$1N109", "$1N110"} <= set(usb.internal_nets)
    pair, = usb.constraints.diff_pairs
    assert {pair.positive_net, pair.negative_net} == {"USB_DP", "USB_DM"}
    assert pair.flow_chain == ["USB1", "D1", "U9"]
    assert any(lock.comp_ref == "USB1" and lock.edge == "BOTTOM" for lock in usb.constraints.spatial_locks)
    assert by_ref["U2"].category == by_ref["U4"].category == "power"
    assert by_ref["U2"] != by_ref["U4"]
    for ref, parts, rail in [("U2", {"C5", "C6", "LED1", "R7", "R12"}, "3V3_SENS"),
                             ("U4", {"C9", "C10", "LED2", "R2", "R11"}, "3V3_MCU")]:
        module = by_ref[ref]
        assert parts <= set(module.members)
        assert next(port.role for port in module.ports if port.net == rail) == "power_out"
    sensor_refs = {"U1", "U6", "U7", "U8", "U10", "U5"}
    assert len({by_ref[ref].pack_id for ref in sensor_refs}) == len(sensor_refs)
    assert all(by_ref[ref].category == "sensor" for ref in sensor_refs)
    for ref, passive_refs in [("U1", {"R3", "C1", "C2"}), ("U6", {"R5", "C11", "C12"}),
                              ("U7", {"R6", "C16", "C17"}), ("U8", {"R8", "C18", "C19"})]:
        assert passive_refs <= set(by_ref[ref].members)
        assert all(dec.target_pin and 2.5 <= dec.max_dist_mm <= 6.0 for dec in by_ref[ref].constraints.decoupling)
    assert {"H2", "OSC1", "SW1", "R13", "R14", "C3"} <= set(by_ref["U3"].members)
    assert {"Q1", "R15", "R19"} <= set(by_ref["Q1"].members)
    assert by_ref["U3"].constraints.layer_policy.policy == "top_only"
