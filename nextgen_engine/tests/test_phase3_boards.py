"""Phase 3 acceptance checks on the real extracted and reserialized boards."""

import json
from pathlib import Path

import pytest

from cpco.eprj3.cli_bridge import LcedaCli
from coopt_v2.adapters import load_board_v2
from coopt_v2.cli import main
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.eval.slice_benchmark import ARM_NAMES, run_slice_benchmark

BOARDS = ("BoardA_USB_Power", "BoardB_MCU_Base", "BoardC_IMU_4L")
ROOT = Path(__file__).resolve().parents[2] / "benchmarks/boards"


def project(name):
    return ROOT / name / f"{name}.eprj3"


@pytest.mark.parametrize("name", BOARDS)
@pytest.mark.parametrize("mode", ["optimize", "fresh"])
def test_placement_round_trip(name, mode, tmp_path, capsys):
    path = project(name)
    scrambled = mode == "fresh"
    request = build_placement_request(path, mode=mode, scramble=scrambled)
    board, contract = request.board, request.contract
    assert contract.layer_policy.policy == "top_only"
    assert not contract.ambiguities
    if scrambled:
        assert audit_board_v2(board, request.previous_placement, contract=contract).overlap_pairs
    if name == BOARDS[2]:
        assert len(board.components) == 61
    assert board.copper_layer_count == (4 if name == BOARDS[2] else 2)
    args = ["place-benchmark", str(path), "--mode", mode, "--json", "--out-dir", str(tmp_path)]
    if scrambled:
        args.append("--scramble")
    if LcedaCli().executable:
        args.append("--validate")
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["engine"] == "cpsat_placer_v2"
    assert report["tier0"] == 0 and report["pin_net_invariant"]
    assert 0 <= report["alignment_before"] <= report["alignment_after"] <= 1
    assert report["decoupling_total"] == len(contract.decoupling) > 0
    assert report["hpwl_mm"] > 0
    if "--validate" in args:
        assert report["validation"]["error"] == 0
    written = load_board_v2(report["written_pcb"])
    assert written.pin_net_identity() == board.pin_net_identity()
    audit = audit_board_v2(written, contract=contract, baseline_board=board)
    assert audit.lexicographic_key()[0] == 0
    assert not audit.overlap_pairs and not audit.component_keepout_violations
    assert not audit.out_of_board_comps and not audit.fixed_comp_violations
    assert not audit.bottom_component_count and not audit.layer_policy_violations
    assert not audit.rigid_drift_violations and not audit.board_edge_violations
    assert sum(item.geom_pass for item in audit.decoupling_reports) == report["decoupling_geom_pass"]


def test_cpsat_beats_both_boardc_baselines(tmp_path):
    validate = bool(LcedaCli().executable)
    report = run_slice_benchmark(project(BOARDS[2]), perturbed=True, placer="cpsat",
                                 out_dir=tmp_path, validate=validate)
    baseline, hpwl, joint = report["arms"].values()
    assert report["placer"] == "cpsat" and report["winner"] == ARM_NAMES[-1]
    assert joint["tier0"] == 0 and joint["pin_net_invariant"]
    assert joint["total_endpoints"] == baseline["total_endpoints"] == hpwl["total_endpoints"]
    assert joint["score"] < min(baseline["score"], hpwl["score"])
    if validate:
        assert report["validation"]["error"] == 0
