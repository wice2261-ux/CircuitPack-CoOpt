"""Independent CoOpt-v2 evaluation."""

from .auditor import AuditReportV2, DecouplingAuditItem, DiffPairAuditItem, ViaPadInteraction, audit_board_v2 as _audit
from .views import ElectricalConnectivityView, IntendedTopologyView, ResourceDependencyView, RoutedLengthView

__all__ = ["ElectricalConnectivityView", "IntendedTopologyView", "ResourceDependencyView", "RoutedLengthView",
           "AuditReportV2", "DecouplingAuditItem", "DiffPairAuditItem", "ViaPadInteraction", "audit_board_v2"]


def audit_board_v2(board, placement=None, *args, **kwargs):
    """Project placement-dependent regions before invoking the independent auditor."""
    contract = args[1] if len(args) > 1 else kwargs.get("contract")
    return _audit(board.with_placed_regions(placement, contract), placement, *args, **kwargs)
