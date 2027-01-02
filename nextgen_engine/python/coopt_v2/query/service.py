"""Validated, read-only entry points shared by local and remote callers."""
from functools import wraps
from inspect import signature
from typing import Any

from pydantic_core import to_jsonable_python

from .components import ComponentsMixin
from .diagnostics import DiagnosticsMixin
from .domain import DomainAnalysisMixin
from .eco_plan import EcoPlanMixin
from .intent import validate_draft
from .models import INPUTS, QueryCoverage, QueryResult
from .placement_eval import PlacementEvalMixin
from .session import EngineeringSession
from .space import SpaceMixin


def _validated(method):
    """Give Python callers and transport adapters the same strict argument checks."""
    schema = INPUTS[method.__name__]
    spec = signature(method)

    @wraps(method)
    def invoke(self, /, *args, **kwargs):
        try:
            params = spec.bind(self, *args, **kwargs).arguments
            params.pop("self")
            values = schema.model_validate(params).model_dump(exclude_none=True)
        except (TypeError, ValueError) as exc:
            return self.error(str(exc))
        try:
            return method(self, **values)
        except ValueError as exc:
            return self.error(str(exc))
    return invoke


class EngineeringQueryService(
    ComponentsMixin, SpaceMixin, PlacementEvalMixin, DiagnosticsMixin, DomainAnalysisMixin, EcoPlanMixin
):
    def __init__(self, session: EngineeringSession):
        self.session = session

    @property
    def components(self):
        s = self.session
        if s.placement is None:
            return s.board.components
        poses = {p.comp_id: p for p in s.placement.poses}
        result = []
        for c in s.board.components:
            if pose := poses.get(c.id):
                fields = pose.model_dump(include={"x_mm", "y_mm", "angle_deg", "layer"})
                c = c.model_copy(update={**fields, "layer_id": 1 if pose.layer == "TOP" else 2})
            result.append(c)
        return result

    def result(self, data, **options):
        s = self.session
        options.setdefault("status", "partial" if options.get("unknowns") else "ok")
        options.setdefault("coverage", QueryCoverage(total=len(data), shown=len(data)))
        return QueryResult(revision=s.revision, board_digest=s.board_digest,
                           contract_digest=s.contract_digest, rule_digest=s.rule_digest,
                           data=to_jsonable_python(data), **options)

    def error(self, message):
        return self.result({"error": message}, status="error", unknowns=[message],
                           evidence_level="UNVERIFIED", coverage=QueryCoverage())

    def page(self, items, cursor, limit, key, data=None, **options):
        return self.group_page({**(data or {}), key: items}, [key], cursor, limit, **options)

    def group_page(self, data, keys, cursor, limit, **options):
        """One cursor spans all named lists. Coverage counts the prefix through this page."""
        start = int((cursor or "0").removeprefix("c"))
        total = sum(len(data[k]) for k in keys)
        if start > total:
            raise ValueError("cursor exceeds result size")
        end = min(total, start + max(1, min(limit, 200)))
        page = dict(data)
        offset = 0
        for key in keys:
            page[key] = data[key][max(0, start - offset):max(0, end - offset)]
            offset += len(data[key])
        return self.result(page, coverage=QueryCoverage(total=total, shown=end), truncated=end < total,
                           next_cursor=f"c{end}" if end < total else None, **options)

    inspect_board = _validated(SpaceMixin.inspect_board)
    query_components = _validated(ComponentsMixin.query_components)
    query_topology = _validated(ComponentsMixin.query_topology)
    analyze_space = _validated(SpaceMixin.analyze_space)
    evaluate_placement = _validated(PlacementEvalMixin.evaluate_placement)
    inspect_diagnostics = _validated(DiagnosticsMixin.inspect_diagnostics)
    check_release_readiness = _validated(DiagnosticsMixin.check_release_readiness)
    analyze_domain = _validated(DomainAnalysisMixin.analyze_domain)
    plan_eco = _validated(EcoPlanMixin.plan_eco)

    @_validated
    def validate_intent_draft(self, draft):
        data = validate_draft(self.session, draft)
        return self.result(data, evidence_level="UNVERIFIED",
                           assumptions=["Static checks only. Placement and routing feasibility are unverified."],
                           unknowns=data["ambiguities"])


def dispatch_tool(session: EngineeringSession, tool_name: str, arguments: dict[str, Any] | None = None) -> QueryResult:
    service = EngineeringQueryService(session)
    if tool_name not in INPUTS:
        return service.error(f"Unknown tool: {tool_name}")
    if arguments is not None and (not isinstance(arguments, dict) or not all(isinstance(k, str) for k in arguments)):
        return service.error("Expected an arguments object")
    return getattr(service, tool_name)(**(arguments or {}))
