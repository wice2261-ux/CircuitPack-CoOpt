"""Shared board preparation, USB fixture pins and external validation."""

import json

from cpco.eprj3.cli_bridge import LcedaCli, LcedaCliError

from ..adapters.eprj3_v2 import infer_layer_operation_policies
from ..protocol import DiffPairStageRef, DiffPairV2Constraint, TypedEndpointRef
from ..protocol.rules import RunPolicyV2


def clear_unlocked_routing(board, *, retention="replace_authorized", evidence_policy="use_source_evidence"):
    """Build a working copy without erasing source evidence or protected identities."""
    policy = RunPolicyV2(routing_retention=retention, evidence_policy=evidence_policy)
    snapshot = board.source_snapshot
    policies = board.layer_operation_policies or infer_layer_operation_policies(board.layer_stack, snapshot)
    if policy.evidence_policy != "use_source_evidence":
        if snapshot:
            snapshot = snapshot.model_copy(update={"source_layer_track_counts": {},
                                                   "source_layer_non_pour_nets": {}})
        generated = {"source_pcb_evidence", "native_layer_type", "inferred_reference_preferred"}
        explicit = [p for p in policies if p.provenance not in generated]
        policies = infer_layer_operation_policies(
            board.layer_stack, snapshot, explicit_only=policy.evidence_policy == "explicit_only",
        ) + explicit

    def retained(items):
        for item in items:
            if item.locked or item.mutation_policy == "preserve":
                yield item
            elif policy.routing_retention != "replace_authorized":
                # Local repair needs a separately authorized window. Until one is
                # supplied the whole board is protected, also at engine ingestion.
                yield item.model_copy(update={"mutation_policy": "preserve"})

    return board.model_copy(update={
        "tracks": list(retained(board.tracks)), "vias": list(retained(board.vias)),
        "geometry_regions": [r for r in board.geometry_regions if r.feature_role != "derived_fill"
                             and (r.feature_role != "derived_teardrop" or r.locked)],
        "source_snapshot": snapshot, "layer_operation_policies": policies,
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
