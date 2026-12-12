"""Stable JSON boundary and single-file interactive HTML dashboard for CoOpt-v2."""

import json
from html import escape
from pathlib import Path

from ..placer.alignment import optical_alignment_score

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "coopt_v2_report.html"


def _dump(items):
    return [item.model_dump(mode="json") for item in items]


def _safe_inline_json(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def build_snapshot(board, contract, placement, routing, audit, iteration, action, accepted, event=None):
    score = audit.lexicographic_key()
    summary = audit.model_dump(mode="json")
    summary.update(tier0=score[0], tier1=score[1], tier2=list(score[4:]),
                   optical_alignment_score=optical_alignment_score(board, placement, contract))
    return dict(iteration=iteration, action=action, accepted=accepted,
                poses=_dump(placement.poses), tracks=_dump(routing.result.tracks), vias=_dump(routing.result.vias),
                witnesses=_dump(routing.feedback.witnesses), channel_loads=_dump(routing.feedback.channel_loads),
                audit_summary=summary, advisor_event=event.model_dump(mode="json") if event else None)


def build_v2_report_payload(board, contract, coopt_result, *, comparison=None, ablation=None) -> dict:
    result = coopt_result
    contract = result.contract or contract
    snapshots = result.snapshots or [
        build_snapshot(board, contract, result.placement, result.routing, result.audit, 0, "winner", True)
    ]
    return dict(board=board.model_dump(mode="json", exclude={"project_path"}),
                contract=contract.model_dump(mode="json"), snapshots=snapshots,
                witnesses=_dump(result.routing.feedback.witnesses),
                channel_loads=_dump(result.routing.feedback.channel_loads),
                advisor_decisions=_dump(result.advisor_decisions), equity_waivers=_dump(result.equity_waivers),
                trials=result.trials, solution_states=result.solution_states(), hotspot_schedule=result.scheduling,
                comparison=comparison, ablation=ablation)


def render_coopt_v2_report_html(payload: dict, output_path: Path | None = None) -> str:
    title = escape(str((payload.get("board") or {}).get("project_name") or "CoOpt-v2"))
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__TITLE__", title).replace("__PAYLOAD_JSON__", _safe_inline_json(payload))
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
