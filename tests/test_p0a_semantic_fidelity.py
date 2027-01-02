import json

import pytest

from coopt_v2.protocol import BoardIRv2, ComponentV2, Contractv2
from cpco.ir import BoardIR, ComponentInstance, ConstraintContract
from cpco.llm.agent_loop import apply_upstream_semantic_patch
from cpco.orchestrator import coopt


@pytest.mark.parametrize("from_file", [True, False])
def test_explicit_contract_reaches_resolver_without_v1_roundtrip(monkeypatch, tmp_path, from_file):
    endpoint = dict(comp_id="part", designator="X", pad_number="1", net="signal")
    original = Contractv2(
        zone_hints=[dict(hint_id="north", targets=["X"], preferred_zone="NORTH")],
        manufacturing=dict(profile_name="fab"), mobility_policies=[dict(comp_ref="X", mode="fixed")],
        diff_pairs=[dict(name="pair", positive_net="p", negative_net="n", max_skew_mm=0.1)],
        layer_policies=[dict(layer_id=1, route_track="forbid")],
        run_policy=dict(placement_mode="fresh"), endpoint_refs=[endpoint],
        equity_waivers=[dict(waiver_id="w", case_signature="case", target_refs=["X"],
                             waived_rule="top_only_allow_bottom")],
    )
    path = tmp_path / "input.json"
    path.write_text(original.model_dump_json(), encoding="utf-8")
    board = BoardIR(project_name="test", components=[ComponentInstance(id="part", designator="X")])
    monkeypatch.setattr(coopt, "resolve_project_files", lambda _: {"root": tmp_path})
    monkeypatch.setattr(coopt, "load_board", lambda _: board)
    monkeypatch.setattr("coopt_v2.adapters.load_board_v2", lambda _: BoardIRv2())
    monkeypatch.setattr("cpco.engines.coopt_v2_bridge.contract_v1_to_v2",
                        lambda *a, **kw: pytest.fail("lossy V1 conversion"))

    class ReachedResolver(Exception):
        pass

    def check_resolver(working, contract):
        assert contract == original
        raise ReachedResolver

    monkeypatch.setattr("coopt_v2.adapters.resolve.resolve_contract_v2", check_resolver)
    with pytest.raises(ReachedResolver):
        coopt.run_coopt_project(tmp_path, **({"contract_path": path} if from_file else {"contract": original}))


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_file_overlay_retains_inferred_constraints(monkeypatch, tmp_path, version):
    board = BoardIR(project_name="test")
    base = ConstraintContract(module_groups=[dict(pack_id="m", members=["X"])],
                              decoupling=[dict(cap_ref="C", target_ic="X")],
                              net_classes=[dict(name="base", nets=["n"], width_mm=0.2, clearance_mm=0.15)])
    monkeypatch.setattr(coopt, "derive_default_contract", lambda _: base)
    path = tmp_path / "input.json"
    data = dict(schema_version=version, net_classes=[dict(name="new", nets=["m"], width_mm=0.3, clearance_mm=0.2)])
    path.write_text(json.dumps(data))
    assert not coopt.load_contract_file(path, board)[0].module_groups
    path.write_text(json.dumps(dict(data, contract_mode="overlay")))
    v1, v2, messages = coopt.load_contract_file(path, board)
    assert not messages and (v2 is not None) == (version == "2.0")
    assert v1.module_groups == base.module_groups and v1.decoupling == base.decoupling
    assert [nc.name for nc in (v2 or v1).net_classes] == ["base", "new"]


def test_unknown_contract_keys(tmp_path):
    path = tmp_path / "input.json"
    board = BoardIR(project_name="test")
    path.write_text('{"typo": true}')
    v1, v2, messages = coopt.load_contract_file(path, board)
    assert v1.schema_version == "1.0" and v2 is None and "typo" in messages[0]
    path.write_text('{"schema_version":"2.0","typo":true,"abc":0}')
    with pytest.raises(ValueError, match=r"Unknown Contractv2 field\(s\): abc, typo"):
        coopt.load_contract_file(path, board)


@pytest.mark.parametrize("distance", [0.4, 11, "2"])
def test_unknown_and_skipped_upstream_keys(distance):
    board = BoardIRv2(components=[ComponentV2(id="part", designator="X")])
    hint = dict(hint_id="z", targets=["X"])
    base = Contractv2(zone_hints=[hint], decoupling=[dict(cap_ref="C", target_ic="X")])
    _, _, messages = apply_upstream_semantic_patch(board, base, {
        "typo": True, "decoupling_max_dist_mm": {"C": distance},
        "zone_hints": [hint, dict(hint_id="other", targets=["missing"])],
    })
    assert "Ignored unsupported upstream patch key: 'typo'" in messages
    for fragment in ("decoupling_max_dist_mm", "duplicate zone_hint", "unknown targets"):
        assert any(fragment in message for message in messages)


def test_native_spacing_does_not_raise_fabrication_width():
    from coopt_v2.protocol import NativeRuleInventory
    from cpco.llm.agent_loop import _routing_floors

    board = BoardIRv2(default_track_width_mm=.10, default_clearance_mm=.12,
                      native_rules=NativeRuleInventory(native_track_mm=.23, native_contact_mm=.21))
    assert _routing_floors(board) == (.10, .23)


@pytest.mark.parametrize("strength,policy,allowed", [
    ("H0", {"allow": True}, False), ("H1", None, False),
    ("H1", {"allow": True, "min_width_mm": .22}, False),
    ("H1", {"allowed_rules": ["allow_power_neck_down"], "min_width_mm": .20}, True),
    ("S2", None, True),
])
def test_upstream_and_review_obey_neck_authority(strength, policy, allowed):
    from coopt_v2.eval import audit_board_v2
    from coopt_v2.protocol import PlacementPlanV2, RoutingResultV2
    from cpco.llm.agent_loop import build_downstream_review_dossier

    board = BoardIRv2(components=[ComponentV2(id="part", designator="X", pads=[
        dict(pad_id="a", pad_number="1", net="rail", width_mm=.4, height_mm=.4)])])
    contract = Contractv2(net_classes=[dict(name="power", nets=["rail"], width_mm=.4,
                                             clearance_mm=.15, strength=strength, relax_policy=policy)])
    patch = {"net_class_neck_down": [{"net_class_name": "power"}]}
    _, changes, warnings = apply_upstream_semantic_patch(board, contract, patch)
    assert bool(changes) is allowed and bool(warnings) is not allowed
    dossier = build_downstream_review_dossier(
        board, PlacementPlanV2(), RoutingResultV2(), contract, audit_board_v2(board, contract=contract),
        native_drc_summary={"error_count": 1, "error_refs": ["rail"]},
    )
    assert bool(dossier["available_revisions"]["net_class_neck_down"]) is allowed


def test_a5_keepout_merge_preserves_distinct_layers():
    board = BoardIRv2(components=[ComponentV2(id="owner", designator="X")])
    base = Contractv2(component_keepouts=[dict(comp_ref="X", layer_ids=[1], prohibit_types=["VIA"])])
    result, _, warnings = apply_upstream_semantic_patch(board, base, {"component_keepouts": [
        dict(comp_ref="owner", layer_ids=[2], prohibit_types=["via"], margin_mm=.2),
        dict(comp_ref="owner", layer_ids=[1], prohibit_types=["via"], margin_mm=.4),
    ]})
    assert not warnings
    assert [(k.layer_ids, k.prohibit_types, k.margin_mm) for k in result.component_keepouts] == [
        ([1], ["VIA"], .4), ([2], ["VIA"], .2)]


def test_a6_decoupling_rebind_suppresses_heuristic_for_only_the_bound_rail():
    from coopt_v2.placer.objective import _functional_links

    def part(ref, x, *pins):
        return ComponentV2(id=f"id-{ref}", designator=ref, x_mm=x, pads=[
            dict(pad_number=num, pad_id=f"{ref}-{num}", net=net, width_mm=.3, height_mm=.3)
            for num, net in pins])

    board = BoardIRv2(components=[
        part("C12", 1, ("1", "VDD"), ("2", "GND")),
        part("U5", 2, ("1", "VDD"), ("2", "GND"), ("3", "signal")),
        part("U6", 20, ("10", "VDD"), ("2", "VDD"), ("17", "VDD"), ("3", "GND")),
    ])
    base = Contractv2(module_groups=[dict(pack_id="local", members=["id-C12", "U5"])],
                      decoupling=[dict(cap_ref="C12", target_ic="U5", power_net="VDD")])
    assert next(_functional_links(board, Contractv2()))[1][0] == "id-U5"
    assert not list(_functional_links(board, base))
    other = base.model_copy(deep=True)
    other.decoupling[0].power_net = "VCC"
    assert next(_functional_links(board, other))[1][0] == "id-U5"

    def bind(contract, target):
        return apply_upstream_semantic_patch(board, contract, {"decoupling_targets": {"C12": target}})

    updated, _, warnings = bind(base, "U6")
    pair, = updated.decoupling
    assert (pair.target_endpoint.comp_id, pair.target_endpoint.pad_number) == ("id-U6", "2")
    assert any("multiple power pins" in w and w in updated.ambiguities for w in warnings)
    assert any("rigid" in w and "local" in w for w in warnings)
    pair.cap_ref = ""
    assert not list(_functional_links(board, updated))
    precise, changes, warnings = bind(updated, dict(target_ic="U6", target_pin="17"))
    assert changes and not any("multiple power pins" in w for w in warnings + precise.ambiguities)
    exact, = precise.decoupling
    assert exact.target_pin == exact.target_endpoint.pad_number == "17"
    assert exact.target_endpoint in precise.endpoint_refs and pair.target_endpoint not in precise.endpoint_refs
    rejected, changes, warnings = bind(precise, dict(target_ic="U6", target_pin="3"))
    assert not changes and warnings and rejected.decoupling == precise.decoupling


@pytest.fixture
def emc_project(tmp_path):
    from test_wave7_dfm_emc import _emc_board

    project = tmp_path / "fixture.eprj3"
    project.write_text(json.dumps({"profile": {"pcbs": {"id": {"title": "layout"}}}}))
    pcb = tmp_path / "pcb" / "layout.epcb2"
    pcb.parent.mkdir()
    _emc_board(pcb)
    return project, pcb


def test_a7a_materialized_stitch_vias_and_a8c_agent_payloads(emc_project, tmp_path, monkeypatch):
    from coopt_v2 import adapters
    from coopt_v2.protocol import RoutingResultV2
    from test_wave7_dfm_emc import _emc_board
    from cpco.llm import agent_loop

    project, pcb = emc_project
    original = pcb.read_bytes()
    writer = adapters.writeback_v2
    payloads = []
    captured = {}
    build = agent_loop.build_downstream_review_dossier

    _, seeded, _ = _emc_board(tmp_path / "seed.epcb2")

    def write(source, plan, routing, dest, **kwargs):
        # Supply a routed island so the real stitching pass has an anchor.
        return writer(source, plan, seeded, dest, **kwargs)

    def inspect(board, plan, routing, contract, audit, **kwargs):
        assert {v.id for v in routing.vias} == {v.id for v in board.vias}
        captured["count"] = audit.via_count
        captured["ids"] = {v.id for v in routing.vias}
        return build(board, plan, routing, contract, audit, **kwargs)

    def native(_, candidate):
        assert candidate != pcb and pcb.read_bytes() == original
        captured["via"] = next(v.id for v in adapters.load_board_v2(candidate).vias if v.id.startswith("cpco_sv_"))
        return {"native_drc_available": True, "error_count": 1, "error_refs": [captured["via"]]}

    def respond(payload):
        payloads.append(payload)
        return {"choices": [{"message": {"content": '{"verdict":"approve"}'}}]}

    monkeypatch.setattr(adapters, "writeback_v2", write)
    monkeypatch.setattr(agent_loop, "build_downstream_review_dossier", inspect)
    monkeypatch.setattr(coopt, "_check_written_pcb", native)
    report = coopt.run_coopt_project(
        project, agent_mode="api", llm_responder=respond, agent_intents=("keep rails short",),
        out_dir=tmp_path, write_back=True, run_native_drc=True, repour_mode="off",
        emit_report_html=False, time_budget_s=1, max_iterations=1)
    upstream = next(p for p in payloads if "schematic" in p)
    downstream = next(p for p in payloads if "available_revisions" in p)
    assert upstream["design_intents"] == downstream["design_intents"] == ["keep rails short"]
    assert set(upstream["schematic"]) == {"sheet_count", "component_count", "wire_count"}
    saved = RoutingResultV2.from_board(adapters.load_board_v2(report.candidate_pcb_path))
    snapshot = report.iterations[-1]
    assert captured["via"] in captured["ids"] == {v.id for v in snapshot.routing.vias} == {v.id for v in saved.vias}
    assert downstream["vias"] == captured["count"] == snapshot.metrics.via_count == len(saved.vias)
    assert downstream["native_drc_summary"]["error_refs"] == [captured["via"]]
    assert downstream["native_drc_routes"] == [{"id": captured["via"], "net": "GND"}]
    assert not report.converged and pcb.read_bytes() == original


@pytest.mark.parametrize("case", ["90pct", "decoupling", "unresolved", "unavailable", "unverified", "native_errors", "pair"])
def test_a7b_no_rule_or_model_approval(case):
    from coopt_v2.eval.auditor import AuditReportV2
    from coopt_v2.protocol import PlacementPlanV2, RoutingResultV2
    from cpco.llm import agent_loop as loop

    audit = AuditReportV2(
        manufacturing_status="unresolved" if case == "unresolved" else "resolved",
        unverified_manufacturing_checks=["width"] if case == "unverified" else [],
        diff_pair_reports=[dict(pair_name="pair", positive_net="p", negative_net="n", via_count=2,
                                vias_per_net={}, max_vias=1, via_pass=False, track_layer_distribution={},
                                connected_endpoints=2, total_endpoints=2, endpoint_connectivity_ratio=1,
                                unconnected_endpoints=[], flow_chain_pass=True)] if case == "pair" else [],
        total_endpoints=10, connected_endpoints=9 if case == "90pct" else 10,
        endpoint_connectivity_ratio=.9 if case == "90pct" else 1,
        decoupling_reports=[dict(cap_ref="C", target_ic="U", target_pin="1", power_net="rail",
                                 pad_geom_dist_mm=1, routed_path_len_mm=5, max_dist_mm=2,
                                 max_routed_len_mm=3, geom_pass=True, routed_pass=False)]
        if case == "decoupling" else [])
    native = {"native_drc_available": case != "unavailable", "error_count": int(case == "native_errors")}
    args = BoardIRv2(), PlacementPlanV2(), RoutingResultV2(), Contractv2(), audit
    dossier = loop.build_downstream_review_dossier(*args, native_drc_summary=native)
    if case == "decoupling":
        assert dossier["decoupling"] == "0/1" and dossier["failed_decoupling"][0]["routed_len_mm"] == 5
    assert loop._rule_downstream_review(dossier)["verdict"] == "escalate_to_human"
    client, _ = loop.create_shared_agent_client("api", responder=lambda _: {
        "choices": [{"message": {"content": '{"verdict":"approve"}'}}]})
    decision, _, _ = loop.review_downstream_audit(*args, mode="api", client=client, native_drc_summary=native)
    assert decision.verdict == "escalate_to_human"
    if case == "decoupling":
        contract = Contractv2(net_classes=[dict(name="supply", nets=["rail"], width_mm=.4, clearance_mm=.15)])
        rule_client, _ = loop.create_shared_agent_client("rule")
        decision, _, revised = loop.review_downstream_audit(
            *args[:3], contract, audit, mode="rule", client=rule_client, native_drc_summary=native)
        assert decision.verdict == "revise_constraints" and revised is not None


def test_a7c_release_tiers():
    from coopt_v2.eval.auditor import AuditReportV2

    audit = AuditReportV2(manufacturing_status="resolved")
    clean = {"native_drc_available": True, "error_count": 0}
    gate = coopt.evaluate_release_gate
    assert gate(audit, {"error": 1}, clean, run_native_drc=True)["release_tier"] == "preview"
    assert gate(audit, None, None)["release_tier"] == "engineering_candidate"
    assert gate(audit, None, clean, run_native_drc=True) == dict(
        release_tier="release", release_status="RELEASE_ELIGIBLE", release_eligible=True, blocking_reasons=[])
    assert gate(audit, None, clean, run_validate=True, run_native_drc=True)["blocking_reasons"] == [
        "validation_not_verified"]
    for summary, reason in [({"native_drc_available": False}, "native_drc_unavailable"),
                            ({**clean, "error_count": 1}, "native_drc_errors")]:
        result = gate(audit, None, summary, run_native_drc=True)
        assert result["release_tier"] == "engineering_candidate" and reason in result["blocking_reasons"]
    audit.unverified_manufacturing_checks = ["clearance"]
    assert "unverified_manufacturing" in gate(audit, None, clean, run_native_drc=True)["blocking_reasons"]


@pytest.mark.parametrize("override", [False, True])
def test_a7c_offline_writeback(emc_project, tmp_path, override):
    project, pcb = emc_project
    original = pcb.read_bytes()
    report = coopt.run_coopt_project(project, write_back=True, allow_partial_writeback=override,
                                     out_dir=tmp_path, repour_mode="off", emit_report_html=False,
                                     max_iterations=1, time_budget_s=1)
    assert report.release_status == "CANDIDATE_NOT_RELEASE_ELIGIBLE" and not report.release_eligible
    assert "native_drc_not_verified" in report.release_blocking_reasons
    diagnostic = (tmp_path / "layout_coopt.epcb2").read_bytes()
    assert diagnostic != original
    if override:
        assert report.writeback_pcb_path == str(pcb) and pcb.read_bytes() == diagnostic
    else:
        candidate = pcb.with_suffix(".candidate.epcb2")
        assert report.candidate_pcb_path == str(candidate) and candidate.read_bytes() == diagnostic
        assert report.writeback_pcb_path is None and pcb.read_bytes() == original


def test_a7c_legacy_writeback_needs_explicit_override(emc_project):
    from cpco.cli import _parser

    project, pcb = emc_project
    original = pcb.read_bytes()
    for override in (False, True):
        flags = ["--allow-partial-writeback"] if override else []
        args = _parser().parse_args(["coopt", str(project), "--write-back", *flags])
        assert args.allow_partial_writeback is override
        report = coopt.run_coopt_project(
            project, placement_engine_spec="minimal", routing_engine_spec="minimal",
            write_back=args.write_back, config=coopt.CoOptConfig(allow_partial_writeback=override))
        assert not report.release_eligible and "physical_audit_missing" in report.release_blocking_reasons
        if override:
            assert report.writeback_pcb_path == str(pcb)
        else:
            assert pcb.read_bytes() == original and report.writeback_pcb_path is None


def test_a8d_preserved_signal_via_is_not_a_mounting_hole():
    from cpco.llm.agent_loop import build_upstream_digest

    board = BoardIRv2(vias=[
        dict(id=role, net=net, feature_role=role, mutation_policy="preserve",
             x_mm=i, y_mm=0, diameter_mm=.6, drill_mm=.3)
        for i, (role, net) in enumerate([("routing_via", "signal"), ("mounting_hole", "")])])
    digest = build_upstream_digest(board, Contractv2())
    assert digest["preserved_via_count"] == 1
    assert [h["x_mm"] for h in digest["mounting_holes"]] == [1]

