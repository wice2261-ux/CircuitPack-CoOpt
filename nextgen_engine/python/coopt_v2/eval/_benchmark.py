"""Shared board preparation, USB fixture pins and external validation."""

import json

from cpco.eprj3.cli_bridge import LcedaCli, LcedaCliError

from ..protocol import DiffPairStageRef, DiffPairV2Constraint, TypedEndpointRef


def clear_unlocked_routing(board):
    return board.model_copy(update={
        "tracks": [t for t in board.tracks if t.locked],
        "vias": [v for v in board.vias if v.locked],
        "geometry_regions": [r for r in board.geometry_regions
                             if r.kind != "copper_zone" or r.locked or not r.is_filled],
    })


def endpoint(components, ref, pin, net, role):
    comp = components[ref]
    matches = [pad for pad in comp.pads if pad.pad_number == pin and pad.net == net]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one pad {ref}.{pin} on {net}")
    return TypedEndpointRef(comp_id=comp.id, designator=ref, pad_number=pin, pad_id=matches[0].pad_id,
                            net=net, role=role)


def usb_pair(components):
    stages = []
    stage_pins = (
        ("USB1", (("A6", "pos", "out"), ("B7", "neg", "out"))),
        ("D1", (("6", "pos", "in"), ("4", "neg", "in"), ("1", "pos", "out"), ("3", "neg", "out"))),
        ("U9", (("5", "pos", "in"), ("6", "neg", "in"))),
    )
    for ref, pins in stage_pins:
        stages.append(DiffPairStageRef(comp_id=components[ref].id, designator=ref, endpoint_refs=[
            endpoint(components, ref, pin, "USB_DP" if polarity == "pos" else "USB_DM", f"diff_{polarity}_{direction}")
            for pin, polarity, direction in pins
        ]))
    return DiffPairV2Constraint(name="DP1", positive_net="USB_DP", negative_net="USB_DM",
                               flow_chain=[stage.designator for stage in stages], stages=stages,
                               endpoint_refs=[endpoint(components, "USB1", "B6", "USB_DP", "generic"),
                                              endpoint(components, "USB1", "A7", "USB_DM", "generic")],
                               width_mm=0.15, gap_mm=0.15, max_vias=2)


def validate_output(output, report):
    try:
        validation = LcedaCli().validate_file(output, lenient=True)
    except LcedaCliError as exc:
        report["validation_error"] = str(exc)
    else:
        report["validation"] = validation["summary"]
        (output.parent / "lceda-validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
