"""Isolated P2 physics & 3D geometry analysis plugins for CoOpt-v2."""

from .base import (
    AnalysisPlugin,
    PluginEvidenceLevel,
    PluginRegistry,
    PluginResult,
    create_default_registry,
    default_registry,
)
from .impedance import (
    ConfirmedLayerDielectric,
    ConfirmedStackupSpec,
    ImpedancePlugin,
    diff_impedance,
    extract_confirmed_stackup,
    microstrip_z0,
    solve_width_for_impedance,
    stripline_z0,
)
from .pdn import (
    PdnPlugin,
    copper_resistivity_ohm_mm,
    ipc2152_temp_rise_c,
)
from .rf import (
    RfPlugin,
    conductor_attenuation_db_per_cm,
    dielectric_attenuation_db_per_cm,
    guided_wavelength_mm,
)
from .step3d import (
    Box3D,
    Component3DModel,
    EnclosureObstacle3D,
    Step3DPlugin,
    StepEnvelope,
    parse_step_bounds,
)
from .thermal import ThermalPlugin

__all__ = [
    "AnalysisPlugin",
    "Box3D",
    "Component3DModel",
    "ConfirmedLayerDielectric",
    "ConfirmedStackupSpec",
    "EnclosureObstacle3D",
    "ImpedancePlugin",
    "PdnPlugin",
    "PluginEvidenceLevel",
    "PluginRegistry",
    "PluginResult",
    "RfPlugin",
    "Step3DPlugin",
    "StepEnvelope",
    "ThermalPlugin",
    "conductor_attenuation_db_per_cm",
    "copper_resistivity_ohm_mm",
    "create_default_registry",
    "default_registry",
    "dielectric_attenuation_db_per_cm",
    "diff_impedance",
    "extract_confirmed_stackup",
    "guided_wavelength_mm",
    "ipc2152_temp_rise_c",
    "microstrip_z0",
    "parse_step_bounds",
    "solve_width_for_impedance",
    "stripline_z0",
]
