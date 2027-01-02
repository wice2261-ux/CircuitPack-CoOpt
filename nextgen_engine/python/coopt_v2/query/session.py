"""Read-only board snapshots. Source changes invalidate derived evidence."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from cpco.eprj3 import load_board, resolve_project_files

from ..adapters import load_board_v2, resolve_contract_v2
from ..eval import audit_board_v2
from ..protocol.rules import resolve_effective_rules


def _digest(model):
    raw = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    return "sha256:" + sha256(raw.encode()).hexdigest()


def _source_digest(path, contract_path):
    paths = [path]
    if path.suffix.lower() == ".eprj3":
        files = resolve_project_files(path)
        paths.extend([files["pcb_path"], *files["sheet_paths"], *files["config_paths"]])
    if contract_path:
        paths.append(contract_path)
    digest = sha256()
    for source in paths:
        # Frame each file so moving bytes across file boundaries changes the hash.
        name = source.relative_to(path.parent).as_posix() if source.is_relative_to(path.parent) else source.name
        digest.update(name.encode() + b"\0")
        if not source.exists():
            digest.update(b"missing\0")
            continue
        raw = source.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return "sha256:" + digest.hexdigest()


class EngineeringSession:
    revision = 1
    _source = None
    component_kb = None

    @classmethod
    def from_path(cls, project_or_pcb_path, *, contract_path=None, contract=None, contract_overlay=False,
                  placement=None, routing=None, audit=None, native_drc_summary=None,
                  validation_summary=None, baseline_audit=None, run_validate=False, run_native_drc=False,
                  component_kb=None):
        if contract_path is not None and contract is not None:
            raise ValueError("Specify only one of contract or contract_path")
        path = Path(project_or_pcb_path).resolve()
        contract_path = Path(contract_path).resolve() if contract_path is not None else None
        source = _source_digest(path, contract_path)
        board = load_board_v2(path)
        options = dict(contract_path=contract_path, contract=deepcopy(contract), contract_overlay=contract_overlay)
        messages = []
        if contract_path:
            from cpco.orchestrator.coopt import load_contract_file

            legacy, current, messages = load_contract_file(
                contract_path, load_board(path), contract_overlay=contract_overlay)
            contract = current or legacy
        elif contract_overlay and contract is not None:
            from cpco.orchestrator.coopt import _contract_views

            legacy, current = _contract_views(load_board(path), contract, True)
            contract = current or legacy
        session = cls.from_board(board, contract, placement=placement, routing=routing, audit=audit,
                                 native_drc_summary=native_drc_summary, validation_summary=validation_summary,
                                 baseline_audit=baseline_audit, run_validate=run_validate, run_native_drc=run_native_drc,
                                 component_kb=component_kb)
        if source != _source_digest(path, contract_path):
            raise ValueError("Project changed while reading snapshot")
        session._source = path, options
        session.source_digest = source
        session.warnings = messages + session.warnings
        return session

    @classmethod
    def from_board(cls, board, contract=None, *, placement=None, routing=None, audit=None,
                   native_drc_summary=None, validation_summary=None, baseline_audit=None,
                   run_validate=False, run_native_drc=False, component_kb=None):
        session = cls()
        session.board = board.model_copy(deep=True)
        session.contract, session.warnings = resolve_contract_v2(session.board, contract)
        session.board_digest = session.source_digest = _digest(session.board)
        session.contract_digest = _digest(session.contract)
        rules = resolve_effective_rules(session.board, session.contract)
        session.rule_digest = "sha256:" + rules.effective_rule_digest.removeprefix("sha256:")
        session.placement = deepcopy(placement)
        session.routing = deepcopy(routing)
        session.audit = deepcopy(audit)
        session.native_drc_summary = deepcopy(native_drc_summary)
        session.validation_summary = deepcopy(validation_summary)
        session.baseline_audit = deepcopy(baseline_audit)
        session.run_validate = run_validate
        session.run_native_drc = run_native_drc
        session.component_kb = component_kb
        return session

    def reload_if_changed(self) -> bool:
        if self._source is None:
            return False
        path, options = self._source
        if _source_digest(path, options["contract_path"]) == self.source_digest:
            return False
        fresh = self.from_path(path, **options, baseline_audit=self.baseline_audit,
                               run_validate=self.run_validate, run_native_drc=self.run_native_drc,
                               component_kb=self.component_kb)
        fresh.revision = self.revision + 1
        self.__dict__.update(vars(fresh))
        return True

    def ensure_audit(self):
        if self.audit is None:
            routing = getattr(self.routing, "result", self.routing)
            return audit_board_v2(*deepcopy((self.board, self.placement, routing, self.contract)))
        return self.audit

    def with_snapshot(self, *, contract=None, placement=None, routing=None, audit=None, native_drc_summary=None,
                      validation_summary=None, baseline_audit=None, run_validate=None, run_native_drc=None,
                      component_kb=None):
        # Do not authorize a changed design using evidence from a previous snapshot.
        changed = any(value is not None for value in (contract, placement, routing, audit))

        def evidence(value, previous):
            return value if changed or value is not None else previous

        child = self.from_board(
            self.board, self.contract if contract is None else contract,
            placement=self.placement if placement is None else placement,
            routing=self.routing if routing is None else routing,
            audit=evidence(audit, self.audit),
            native_drc_summary=evidence(native_drc_summary, self.native_drc_summary),
            validation_summary=evidence(validation_summary, self.validation_summary),
            baseline_audit=self.baseline_audit if baseline_audit is None else baseline_audit,
            run_validate=self.run_validate if run_validate is None else run_validate,
            run_native_drc=self.run_native_drc if run_native_drc is None else run_native_drc,
            component_kb=self.component_kb if component_kb is None else component_kb,
        )
        child.revision = self.revision + 1
        child.source_digest = self.source_digest
        return child
