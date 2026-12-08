"""Conversions at the EasyEDA PCB and design-rule boundaries."""

MM_PER_MIL = 0.0254
MM_PER_RULE_UNIT = 0.254


def mil_to_mm(value: float) -> float:
    return value * MM_PER_MIL


def mm_to_mil(value: float) -> float:
    return value / MM_PER_MIL


def rule_unit_to_mm(value: float) -> float:
    return value * MM_PER_RULE_UNIT


def mm_to_rule_unit(value: float) -> float:
    return value / MM_PER_RULE_UNIT
