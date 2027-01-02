"""Public CoOpt-v2 interchange types."""

from .consistency import ContactEvidence, DefectDiff, DefectKey, LengthMetricKind, SolveStatus
from .rules import (
    RuleValue, NativeRuleInventory, LayerPhysEntryV2, LayerSpecV2, LayerOperationPolicyV2,
    SourceSnapshotV2, ManufacturingProfileV2, RunPolicyV2, ResolvedRuleSet, resolve_effective_rules,
)
from .board import (
    BBox2D, BoardIRv2, ComponentV2, DiffPairV2, GeometryRegion, NetV2, PadV2,
    Point2D, TrackV2, ViaV2,
)
from .physics import (
    Box3D, Component3DModel, ConfirmedLayerDielectric, ConfirmedStackupSpec, EnclosureObstacle3D,
)
from .intents import (
    Assembly3DCheck, CopperPourIntent, CurrentLoop, ElectricalPath, GroundDomain, HeightRegion,
    ImpedanceTarget, IntentCompileStatus, IntentEvaluation, IntentEvalStatus, IntentMeta, IntentPatch,
    IntentPrimitive, IntentReceipt, IntentStrength, LengthBudgetSpec, LoopEndpoint, PatchOperation,
    PowerBranch, RegionConstraint, ReturnReference, ShieldBoundary, SidePolicy, SpatialRelation,
    SymmetryArray, TestAccess, ThermalRelation, ViaPattern,
)
from .constraints import (
    ContractV21,
    AnchorHintV2, ComponentKeepoutV2, ConstraintTier, Contractv2, DecouplingV2Constraint, DiffPairStageRef,
    DiffPairV2Constraint, EquityWaiver, LayerPolicyV2, ModuleGroupV2, NetClassV2,
    NeckDownPolicyV2, WidthProfileV2,
    MobilityPolicy, SpatialLockV2, TypedEndpointRef, ZoneHint, resolve_mobility_policies,
)
from .eco import EcoReport, EcoRequest, EcoScope
from .feedback import (
    BendersCut, ChannelEdgeLoad, ConflictWitness, Feedbackv2, ForcePush, RelocationQuote,
    RoutingOutputV2, RoutingResultV2,
)
from .spi import (
    ComponentPoseV2, EngineCapabilities, PlacementEngineV2, PlacementPlanV2,
    PlacementRequestV2, PourRealizationMode, RoutingEngineV2, RoutingRequestV2, SubprocessEngineError,
    SubprocessEngineV2, assert_capabilities_compatible,
)

__all__ = [
    "EcoReport", "EcoRequest", "EcoScope",
    "ContractV21", "IntentCompileStatus", "IntentEvaluation", "IntentEvalStatus", "IntentMeta", "IntentPatch",
    "IntentPrimitive", "IntentReceipt", "IntentStrength", "LengthBudgetSpec", "PatchOperation", "RegionConstraint",
    "SpatialRelation", "SymmetryArray",
    "CopperPourIntent", "CurrentLoop", "ElectricalPath", "GroundDomain", "HeightRegion",
    "LoopEndpoint", "PowerBranch", "ReturnReference", "ShieldBoundary", "SidePolicy",
    "ThermalRelation", "ViaPattern",
    "Assembly3DCheck", "ImpedanceTarget", "TestAccess",
    "Box3D", "Component3DModel", "ConfirmedLayerDielectric", "ConfirmedStackupSpec", "EnclosureObstacle3D",
    "ContactEvidence", "DefectDiff", "DefectKey", "LengthMetricKind", "SolveStatus",
    "RuleValue", "NativeRuleInventory", "LayerPhysEntryV2", "LayerSpecV2", "LayerOperationPolicyV2",
    "SourceSnapshotV2", "ManufacturingProfileV2", "RunPolicyV2", "ResolvedRuleSet", "resolve_effective_rules",
    "BBox2D", "BoardIRv2", "ComponentV2", "DiffPairV2", "GeometryRegion", "NetV2",
    "PadV2", "Point2D", "TrackV2", "ViaV2", "AnchorHintV2", "ConstraintTier", "Contractv2",
    "ComponentKeepoutV2", "DecouplingV2Constraint", "DiffPairStageRef", "DiffPairV2Constraint", "EquityWaiver",
    "LayerPolicyV2", "ModuleGroupV2", "NetClassV2", "SpatialLockV2", "TypedEndpointRef",
    "MobilityPolicy", "resolve_mobility_policies",
    "NeckDownPolicyV2", "WidthProfileV2",
    "ZoneHint", "BendersCut", "ChannelEdgeLoad", "ConflictWitness", "Feedbackv2",
    "ForcePush", "RelocationQuote", "RoutingOutputV2", "RoutingResultV2", "ComponentPoseV2",
    "EngineCapabilities", "PlacementEngineV2", "PlacementPlanV2", "PlacementRequestV2",
    "PourRealizationMode", "RoutingEngineV2", "RoutingRequestV2", "SubprocessEngineError", "SubprocessEngineV2",
    "assert_capabilities_compatible",
]
