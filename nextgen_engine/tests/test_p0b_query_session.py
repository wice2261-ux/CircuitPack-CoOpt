"""Regression checks for the read-only P0-B engineering interface."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from typing import get_args

import pytest

from coopt_v2.protocol import (
    BoardIRv2, ComponentPoseV2, Contractv2, GeometryRegion, PlacementPlanV2, RoutingOutputV2, RoutingResultV2,
)
from coopt_v2.query import (
    EngineeringQueryService, EngineeringSession, EvidenceLevel, P0C_TOOL_NAMES, P1_TOOL_NAMES, QueryResult,
    TOOL_SCHEMAS, dispatch_tool, mcp_tool_schemas, openai_tool_schemas,
)

PROJECT = Path(__file__).resolve().parents[2] / "benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3"


def hashes():
    return {p: sha256(p.read_bytes()).hexdigest() for p in PROJECT.parent.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def session():
    before = hashes()
    s = EngineeringSession.from_path(PROJECT)
    board, contract = s.board.model_dump_json(), s.contract.model_dump_json()
    yield s
    assert hashes() == before
    assert board == s.board.model_dump_json() and contract == s.contract.model_dump_json()


@pytest.fixture
def api(session):
    return EngineeringQueryService(session)


def test_schema_and_envelopes(session):
    cases = {
        "inspect_board": {"sections": ["capabilities"]}, "query_components": {},
        "query_topology": {"mode": "net"}, "analyze_space": {"mode": "edge_slots"},
        "evaluate_placement": {"mode": "congestion"},
        "validate_intent_draft": {"draft": {}}, "inspect_diagnostics": {}, "check_release_readiness": {},
        "analyze_domain": {"mode": "decoupling"}, "plan_eco": {"mode": "affected_nets"},
    }
    assert tuple(cases) == P1_TOOL_NAMES == tuple(t["name"] for t in TOOL_SCHEMAS)
    assert len(P0C_TOOL_NAMES) == 8 and len(P1_TOOL_NAMES) == 10
    assert mcp_tool_schemas() == TOOL_SCHEMAS
    assert [t["function"]["parameters"] for t in openai_tool_schemas()] == [t["inputSchema"] for t in TOOL_SCHEMAS]
    for name, args in cases.items():
        r = dispatch_tool(session, name, args)
        assert QueryResult.model_validate_json(r.model_dump_json()) == r
        assert r.status != "error" and r.revision == 1
        for digest in (r.board_digest, r.contract_digest, r.rule_digest, session.source_digest):
            assert re.fullmatch("sha256:[a-f0-9]{64}", digest)
        assert r.coverage.shown <= r.coverage.total
        assert r.truncated == (r.coverage.shown < r.coverage.total) == bool(r.next_cursor)
        assert r.evidence_level in get_args(EvidenceLevel)
    capabilities = dispatch_tool(session, "inspect_board", cases["inspect_board"]).data["capabilities"]
    for name in ("evaluate_placement", "fit_group", "fit_array", "analyze_domain", "plan_eco"):
        assert capabilities[name]["status"] == "SUPPORTED"
    for name in ("controlled_impedance", "thermal_physics", "STEP"):
        assert capabilities[name]["status"] == "UNSUPPORTED"
    assert dispatch_tool(session, "nonexistent_tool").status == "error"
    assert capabilities["analyze_space"]["status"] == "SUPPORTED"


def test_pagination(api):
    cursor, ids = "c0", []
    for _ in range(7):
        r = api.query_components(cursor=cursor, limit=10)
        ids.extend(c["comp_id"] for c in r.data["components"])
        assert r.coverage.total == 61 and r.coverage.shown == len(ids)
        assert r.truncated == (len(ids) < 61)
        cursor = r.next_cursor
    assert not cursor and len(set(ids)) == len(ids) == 61
    assert api.query_components(cursor="10", limit=0).data["components"][0]["comp_id"] == ids[10]
    assert api.query_components(limit=500).coverage.shown == 61
    assert api.query_components(refs=["missing"]).unknowns
    for args in [{"cursor": "-1"}, {"cursor": "c62"}, {"filter": {"locked": "yes"}}, {"sections": ["bad"]}]:
        assert api.query_components(**args).status == "error"


def test_board(api):
    r = api.inspect_board(["overview", "stackup", "rules", "mechanical", "pours", "capabilities"])
    overview, stack = r.data["overview"], r.data["stackup"]
    assert overview["component_count"] == 61 and overview["copper_layer_count"] == 4
    assert overview["mounting_hole_count"] == len(r.data["mechanical"]["mounting_holes"]) == 4
    assert all(not h.get("net") for h in r.data["mechanical"]["mounting_holes"])
    assert any(l["permittivity_raw"] == 0 and l["layer_role"] == "dielectric" for l in stack["layer_phys_raw"])
    assert not stack["impedance_calculation_supported"] and any("permittivity" in u for u in r.unknowns)
    assert r.data["pours"] and r.data["rules"]["fab_min_track_width_mm"] > 0


def test_twins(api):
    rows = api.query_components(["U2", "U4"], sections=["bom", "pins", "schematic", "ownership", "mobility"])
    assert len(rows.data["components"]) == 2
    for row in rows.data["components"]:
        assert row["bom"]["manufacturer_part"] == "TPS7A2033PDBVR"
        assert [p["pin_name"] for p in row["pins"]] == ["IN", "GND", "EN", "NC", "OUT"]
        assert row["schematic"]["nearest_text_notes"][0]["text"] == {"U2": "传感器电源", "U4": "MCU电源"}[row["designator"]]
        assert "fixed_reasons" in row["mobility"] and "shared_rail_passives" in row["ownership"]
    assert api.query_components(filter={"search": "tps7a2033pdbvr"}).coverage.total >= 2


def test_topology(api, session):
    q = api.query_topology
    net = max(q("net", limit=200).data["nets"], key=lambda n: n["pad_count"])
    r = q("net", net=net["name"], limit=1)
    assert r.truncated and r.coverage.total == net["pad_count"]
    assert r.data["endpoints"][0]["estimated_corridor_width_mm"] > 0
    pack = q("module").data["modules"][0]
    assert "external_cut_nets" in q("module", module_id=pack["pack_id"]).data["module"]
    sub = q("subcircuit", seed_refs=["U2"], include_rails=True, hops=5, limit=200)
    assert sub.data["connecting_nets"] and sub.data["schematic_neighbors"]
    assert max(c["hops"] for c in sub.data["components"]) <= 3
    assert q("resolve_endpoint", comp_ref="U2", pin_or_net="in").data["resolved"]["pad_number"] == "1"
    c, rail = next((c, p.net) for c in session.board.components for p in c.pads
                   if p.net and sum(other.net == p.net for other in c.pads) > 1)
    r = q("resolve_endpoint", comp_ref=c.id, pin_or_net=rail)
    assert r.data["ambiguous"] and not r.data["resolved"] and r.unknowns
    assert q("resolve_endpoint", comp_ref=c.id, pin_or_net="missing").unknowns


def test_space(api, session):
    q = api.analyze_space
    assert q("region").status == "error"
    region = q("region", bbox=session.board.board_outline_bbox.model_dump(), limit=200)
    assert len(region.data["components"]) == 61 and region.truncated
    free = q("free_space")
    assert free.data["occupied_area_mm2"] + free.data["free_area_mm2"] == pytest.approx(free.data["net_usable_area_mm2"])
    assert free.data["rectangles"] and free.evidence_level == "HEURISTIC_ESTIMATE" and free.assumptions
    escape = q("area_escape", comp_refs=["U2"]).data["components"][0]
    assert escape["pad_count"] == 5 and escape["min_pitch_mm"] > 0 and escape["routing_halo_mm"] >= 0
    edges = q("edge_slots").data["edges"]
    assert {e["edge"] for e in edges} == {"TOP", "BOTTOM", "LEFT", "RIGHT"}
    for edge in edges:
        lengths = [s["length_mm"] for s in edge["free_intervals"]]
        assert lengths == sorted(lengths, reverse=True)


def test_draft(api, session):
    before = session.revision, session.contract_digest, session.contract.model_dump_json()
    draft = {"typo": [], "spatial_relations": [], "current_loops": [], "thermal_relations": [], "impedance_targets": [],
             "anchor_hints": [{"comp_ref": "U2", "x_mm": -100000, "y_mm": -100000}],
             "net_classes": [{"name": "test", "nets": [session.board.nets[0].name], "width_mm": 0.001}],
             "decoupling_targets": {"missing": {"target_ic": "U2", "target_pin": "999"}}}
    data = api.validate_intent_draft(draft).data
    assert not data["valid"] and data["unknown_keys"] == ["typo"]
    assert {item["phase"] for item in data["unsupported_items"]} == {"P2"}
    assert {item["key"] for item in data["unsupported_items"] if item["phase"] == "P2"} == {
        "impedance_targets"}
    for reason in ("H0_RULE_CONFLICT", "outside board", "Unknown component"):
        assert reason in str(data["errors"])
    c = next(c for c in session.board.components if c.designator == "U2")
    valid = api.validate_intent_draft({"anchor_hints": [{"comp_ref": "U2", "x_mm": c.x_mm, "y_mm": c.y_mm}]}).data
    assert valid["valid"] and valid["preview_changes"]
    assert before == (session.revision, session.contract_digest, session.contract.model_dump_json())


def test_diagnostics_and_release(api, session):
    q = api.inspect_diagnostics
    r = q(limit=1)
    assert r.truncated and r.data["summary"]["tier0"] == session.ensure_audit().lexicographic_key()[0]
    assert {"severity", "category", "detail", "refs"} <= r.data["violations"][0].keys()
    assert "no_routing_feedback_attached" in q("hotspot").unknowns
    residual = q("residuals").data["decoupling"][0]
    assert {"constraint_id", "endpoint_digest", "length_uncertain", "target_pin"} <= residual.keys()
    trace = q("explain_intent", constraint_id=residual["constraint_id"]).data
    assert trace["source_parameters"] and residual in trace["residual"]
    assert q("explain_intent", intent_id="missing").data["status"] == "NOT_FOUND"
    child = session.with_snapshot(baseline_audit=session.ensure_audit())
    release = EngineeringQueryService(child).check_release_readiness().data
    assert release["release_status"] == "CANDIDATE_NOT_RELEASE_ELIGIBLE" and not release["release_eligible"]
    delta = release["defect_delta"]
    assert delta["tier0_delta"] == delta["tier1_delta"] == delta["connected_endpoints_delta"] == 0
    assert not delta["new_defects"] and not delta["resolved_defects"]
    assert child.revision == 2 and session.revision == 1 and child.board is not session.board


def test_native_lookup(session):
    route = RoutingResultV2.from_board(session.board)
    route.vias[0].id = "cpco_sv_test"
    route.tracks[0].id = "cpco_cg_test"
    ids = ["cpco_sv_test", "cpco_cg_test", "U2", "U2.1", "missing"]
    child = session.with_snapshot(routing=route, native_drc_summary={"items": [{"object_ids": ids}]})
    r = EngineeringQueryService(child).inspect_diagnostics("native_drc")
    assert {o["object_kind"] for o in r.data["items"][0]["objects"]} == {"component", "pad", "via", "track"}
    assert any("missing" in u for u in r.unknowns)


def test_reload_and_dispatch(tmp_path):
    path = shutil.copytree(PROJECT.parent, tmp_path / "copy") / PROJECT.name
    contract = tmp_path / "contract.json"
    contract.write_text('{"schema_version":"2.0","name":"test"}')
    s = EngineeringSession.from_path(path, contract_path=contract)
    assert s.contract.name == "test"
    source, stat = s.source_digest, path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 20))
    assert not s.reload_if_changed()
    path.write_bytes(path.read_bytes() + b" ")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert s.reload_if_changed() and s.source_digest != source and s.revision == 2
    assert not s.reload_if_changed()
    contract.write_text('{"schema_version":"2.0","unknown":1}')
    with pytest.raises(ValueError, match="Unknown Contractv2"):
        s.reload_if_changed()
    assert s.revision == 2 and s.contract.name == "test"
    contract.write_text('{"schema_version":"1.0","name":"legacy"}')
    assert s.reload_if_changed() and s.contract.name == "legacy" and s.revision == 3
    for revision, pattern in enumerate(("*.ecfg", "*.esch2", "*.epcb2"), start=4):
        source_file = next(path.parent.rglob(pattern))
        source_file.write_bytes(source_file.read_bytes() + b" ")
        assert s.reload_if_changed() and s.revision == revision


def test_snapshot_geometry_and_feedback(session):
    comp = session.board.components[0]
    pose = ComponentPoseV2.from_component(comp)
    pose.x_mm += 1
    placement = PlacementPlanV2(poses=[pose], metrics={"frozen_by_solver": 1})
    output = RoutingOutputV2(result=RoutingResultV2.from_board(session.board))
    output.feedback.failure_counts_by_code["blocked"] = 2
    child = session.with_snapshot(placement=placement, routing=output)
    assert child.audit is None and not child.reload_if_changed()
    api = EngineeringQueryService(child)
    assert api.query_components([comp.id]).data["components"][0]["bom"]["pose"]["x_mm"] == pose.x_mm
    assert api.inspect_diagnostics("hotspot").data["failure_counts_by_code"] == {"blocked": 2}
    assert api.inspect_diagnostics("residuals").data["placement_metrics"]["frozen_by_solver"] == 1
    assert session.board.components[0].x_mm != pose.x_mm


def test_hard_rules_and_target_pins(session):
    contract = session.contract.model_copy(deep=True)
    contract.layer_policy.intent_id = "mandatory"
    contract.layer_policy.strength = "H0"
    contract.layer_policy.policy = "top_only"
    q = EngineeringQueryService(session.with_snapshot(contract=contract)).validate_intent_draft
    result = q({"waivers": [{"intent_id": "mandatory", "waived_rule": "top_only_allow_bottom"}]})
    assert "H0_RULE_CONFLICT" in str(result.data["errors"])
    assert not q({"layer_policy": {"policy": "both"}}).data["valid"]
    pair = contract.decoupling[0]
    bad = q({"decoupling_targets": {pair.cap_ref: {"target_ic": pair.target_ic, "target_pin": "nonexistent"}}})
    assert "target_pin" in str(bad.data["errors"])
    multi = next(d for d in contract.decoupling if any(
        c.designator == d.target_ic and sum(p.net == d.power_net for p in c.pads) > 1
        for c in session.board.components))
    assert q({"decoupling_targets": {multi.cap_ref: multi.target_ic}}).data["ambiguities"]


def test_polygon_hole_and_grid():
    board = BoardIRv2(geometry_regions=[GeometryRegion(
        kind="board_outline", region_id="outline", outer_ring_mm=[(0, 0), (6, 0), (6, 4), (0, 4)],
        holes_mm=[[(2, 1), (4, 1), (4, 3), (2, 3)]],
    )])
    api = EngineeringQueryService(EngineeringSession.from_board(board, Contractv2()))
    free = api.analyze_space("free_space")
    assert free.data["gross_area_mm2"] == 24 and free.data["free_area_mm2"] == 20
    assert [r["area_mm2"] for r in free.data["rectangles"]] == [8, 8, 6, 6]
    assert api.analyze_space("region", [2, 1, 4, 3]).data["free_area_mm2"] == 0
    assert api.analyze_space("free_space", grid_step_mm=0).status == "error"


@pytest.mark.parametrize("project,count", [("BoardA_USB_Power", 12), ("BoardB_MCU_Base", 11)])
def test_other_projects_and_standalone(project, count):
    folder = PROJECT.parent.parent / project
    for path in (folder / f"{project}.eprj3", next((folder / "pcb").glob("*.epcb2"))):
        s = EngineeringSession.from_path(path)
        api = EngineeringQueryService(s)
        assert api.inspect_board().data["overview"]["component_count"] == count
        rows = api.query_components(sections=["bom", "pins", "schematic"])
        assert rows.coverage.total == count and not s.reload_if_changed()
        if path.suffix == ".epcb2":
            assert rows.unknowns and all(not c["schematic"]["nearest_text_notes"] for c in rows.data["components"])
