import pytest
from pydantic import ValidationError

from cpco.ir import BoardIR, ComponentInstance, ConstraintContract, ModuleGroupConstraint
from cpco.ir.units import mil_to_mm, mm_to_mil, mm_to_rule_unit, rule_unit_to_mm


@pytest.mark.parametrize("value", [0, -491.234567, 1, 1234.56789123])
def test_length_round_trips(value):
    assert mm_to_mil(mil_to_mm(value)) == pytest.approx(value, abs=1e-10)
    assert mm_to_rule_unit(rule_unit_to_mm(value)) == pytest.approx(value, abs=1e-10)
    assert mil_to_mm(1000) == pytest.approx(25.4)
    assert rule_unit_to_mm(100) == pytest.approx(25.4)


def test_board_contract_and_independent_defaults():
    board = BoardIR(project_name="放置", components=[{"id": "u", "designator": "U1"}])
    assert BoardIR.model_validate_json(board.model_dump_json()) == board
    assert board.components[0].x_mm == 0
    group = ModuleGroupConstraint(pack_id="core", members=["U1", "C1"])
    assert group.mode == "rigid"
    contract = ConstraintContract.model_validate({
        "module_groups": [group],
        "diff_pairs": [{"name": "USB", "positive_net": "USB_DP", "negative_net": "USB_DM"}],
        "decoupling": [{"cap_ref": "C1", "target_ic": "U1"}],
        "layer_policy": {"locked_layers": {"U1": "TOP"}},
        "spatial_locks": [{"comp_ref": "J1", "lock_type": "board_edge", "edge": "LEFT"}],
        "net_classes": [{"name": "signal", "nets": ["USB_DP"], "width_mm": 0.15,
                         "clearance_mm": 0.2}],
    })
    assert ConstraintContract.model_validate_json(contract.model_dump_json()) == contract
    assert contract.preserve_schematic_pins
    assert contract.diff_pairs[0].max_vias == 2
    assert contract.layer_policy.policy == "prefer_top"
    assert ConstraintContract().layer_policy.locked_layers == {}
    with pytest.raises(ValidationError):
        ComponentInstance(id="u", designator="U1", layer="SIDE")
    with pytest.raises(ValidationError):
        ModuleGroupConstraint(pack_id="core", members=[], mode="flexible")
