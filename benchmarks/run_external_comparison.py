"""Sequential A4a comparison. Run with the project Python on Windows."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp
from time import monotonic

from run_ladder_acceptance import BOARDS, ROOT

from cpco.eprj3 import LcedaCli
from cpco.orchestrator import run_coopt_project
from coopt_v2.adapters.eprj3_v2 import load_board_v2, resolve_project_files, writeback_v2
from coopt_v2.adapters.repour import _REBUILD, rebuild_pours_headless
from coopt_v2.adapters.resolve import _legacy_board, resolve_contract_v2
from cpco.engines.coopt_v2_bridge import contract_v1_to_v2
from cpco.orchestrator.coopt import derive_default_contract
from coopt_v2.eval._benchmark import clear_unlocked_routing
from coopt_v2.eval.auditor import audit_board_v2
from coopt_v2.protocol.feedback import RoutingResultV2
from coopt_v2.protocol.spi import PlacementPlanV2, PlacementRequestV2, RoutingRequestV2
from coopt_v2.router import resolve_routing_engine

BASE = ROOT / "work_temp/route_a_a4"
FREE = BASE / "tools/freerouting-cli-2.6.0/freerouting-cli.exe"
ARMS = ("reference_original", "L5_coopt_v2", "L5_freerouting", "L5_lceda_native",
        "L7_coopt_v2", "L7_lceda_native")
READY = _REBUILD[:_REBUILD.index("const poured")]
EXPORT = """
const file = await eda.pcb_ManufactureData.getDsnFile('board.dsn');
return {name:file.name, text:await file.text()};
"""
IMPORT = """
const file = new File([new Uint8Array(SES_BYTES)], 'board.ses', {type:'text/plain'});
const imported = await eda.pcb_Document.importAutoRouteSesFile(file);
if (imported === false) throw new Error('SES import returned false');
"""
JOBS = """
const doc = eda.pcb_Document, start = Date.now(), jobs = [];
const jobDeadline = start + BUDGET;
async function run(kind, end) {
    const begin = Date.now();
    if (begin >= end) return 'timeout';
    const job = kind === 'layout' ? await doc.startAutoLayout() :
        await doc.startAutoRouting({optimization:1, existingPrimitiveMode:'keep'});
    const id = job?.jobId ?? job;
    if (!id) throw new Error('No job ID: '+JSON.stringify(job));
    const info = {kind, id};
    jobs.push(info);
    try {
        while (true) {
            const s = info.last = await doc.getAutoJobStatus(id);
            if (s.state === 'completed') return Date.now() <= end ? 'ok' : 'timeout';
            if (['failed','canceled'].includes(s.state)) return 'error';
            if (Date.now() >= end) {
                info.cancel = await doc.cancelAutoJob(id);
                return 'timeout';
            }
            await new Promise(r => setTimeout(r, Math.min(200, Math.max(0,end-Date.now()))));
        }
    } catch(e) {
        info.error = String(e);
        try {info.cancel = await doc.cancelAutoJob(id)} catch(err) {info.cancelError = String(err)}
        return 'error';
    } finally {
        info.ms = Date.now()-begin;
        if (info.last?.state !== 'completed') {
            try { info.log = await doc.getAutoJobLog(id) } catch(e) { info.logError = String(e) }
        }
    }
}
let status = JOINT ? await run('layout',start+BUDGET*0.4) : 'ok';
if (status === 'ok') status = await run('routing',jobDeadline);
return {status,jobs};
"""


def stop():
    result = subprocess.run([LcedaCli().executable, "stop"], capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"stop failed: {result.stdout!r} {result.stderr!r}")


def freeroute(folder, exe, row):
    ses = folder / "board.ses"
    cmd = [str(exe), "-de", str(folder / "board.dsn"), "-do", str(ses), "-mp", "50", "-l", "en"]
    row["command"] = cmd
    with (folder / "stdout.log").open("wb") as out, (folder / "stderr.log").open("wb") as err:
        start = monotonic()
        try:
            process = subprocess.run(cmd, cwd=folder, stdout=out, stderr=err, timeout=row["budget_s"])
            row["exit_code"] = process.returncode
        finally:
            row.update(router_s=round(monotonic()-start, 3), ses_generated=ses.is_file())
    if process.returncode or not ses.is_file():
        raise RuntimeError(f"FreeRouting exit {process.returncode}, SES={ses.exists()}, see stdout/stderr.log")
    return IMPORT.replace("SES_BYTES", json.dumps(list(ses.read_bytes()), separators=(",", ":")))


def external(project, folder, exe, row):
    budget = row["budget_s"]
    cli = LcedaCli(timeout=budget+120)
    opened = cli._value("open", "--path", str(project), "--headless", "true")
    sid = opened.get("sessionId") if isinstance(opened, dict) else opened
    if not sid:
        raise RuntimeError(f"No session: {opened}")

    def invoke(name, code):
        path = folder / (name + ".js")
        path.write_text(code, encoding="utf-8")
        return cli._value("invoke", "--session", str(sid), "--code-file", str(path),
                          "--timeout", str((budget+100)*1000))

    try:
        prefix = ""
        if row["arm"] == "L5_freerouting":
            dsn = invoke("export", READY + EXPORT)
            (folder / "board.dsn").write_bytes(dsn["text"].encode())
            prefix = freeroute(folder, exe, row)
        else:
            code = JOBS.replace("BUDGET", str(budget*1000)).replace(
                "JOINT", json.dumps(row["arm"].startswith("L7")))
            result = invoke("jobs", READY + code)
            row.update(result)
            row["router_s"] = sum(j["ms"] for j in result["jobs"])/1000
            if result["status"] != "ok":
                last = result["jobs"][-1]
                row["error"] = json.dumps({k: v for k, v in last.items() if k != "log"}, ensure_ascii=False)
                return
        save = _REBUILD[_REBUILD.index("const poured"):] if row["has_pours"] else """
if (!await eda.pcb_Document.save()) throw new Error('PCB save failed');
return {saved:true};
"""
        row["save"] = invoke("save", prefix + save)
        if not row["save"]["saved"]:
            raise RuntimeError("Save failed")
    finally:
        cli._value("session", "close", "--session", str(sid), "--destroy")
    path = folder / "final.epcb2"
    shutil.copyfile(resolve_project_files(project)["pcb_path"], path)
    return path


def solve(project, folder, source, placement, contract, exe, row):
    arm, budget = row["arm"], row["budget_s"]
    if arm == "L7_coopt_v2":
        report = run_coopt_project(project, out_dir=folder / "coopt", agent_mode="off",
                                   placer_mode="cpsat", repour_mode="auto", max_iterations=3,
                                   run_validate=True, emit_report_html=False, time_budget_s=budget)
        row["repour_summary"] = report.repour_summary
        if row["has_pours"]:
            row["repour_ok"] = (report.repour_summary or {}).get("status") == "verified"
        return Path(report.writeback_pcb_path)
    if arm != "L5_coopt_v2":
        return external(project, folder, exe, row)
    board = clear_unlocked_routing(source)
    request = RoutingRequestV2(board=board, contract=contract, placement=placement,
                               time_budget_s=budget, pour_realization_mode="conservative_preview")
    engine = resolve_routing_engine("rust")
    start = monotonic()
    output = engine.route(request)
    row.update(router_s=round(monotonic()-start, 3), solve_status=output.feedback.solve_status)
    path = folder / "routed.epcb2"
    writeback_v2(resolve_project_files(project)["pcb_path"], placement, output.result, path,
                 replace_unlocked=True, clear_unlocked_fills=True)
    if row["has_pours"]:
        final = folder / "final.epcb2"
        rebuild_pours_headless(project, path, final)
        row["repour_ok"] = True
        return final
    return path


def poses(board):
    return {p.comp_id: p for p in PlacementPlanV2.from_board(board).poses}


def physical_metrics(path, baseline, contract, row):
    row["final_pcb"] = str(path)
    reloaded = load_board_v2(path)
    if row["has_pours"] and row["arm"] != "reference_original":
        row["repour_ok"] = row["repour_ok"] is not False and b'"type":"POURED"' in path.read_bytes()
    row["source_placement_preserved"] = poses(reloaded) == poses(baseline)
    audit = audit_board_v2(reloaded, contract=contract, baseline_board=baseline,
                           pour_realization_mode="disabled")
    c, n = audit.connected_endpoints, audit.total_endpoints
    hard, statute = audit.lexicographic_key()[:2]
    violations = audit.copper_clearance_violations
    if violations:
        row.update(short_violations=sum(1 for v in violations if v.get("short")),
                   min_clearance_mm=round(min(v["clearance_mm"] for v in violations), 4))
    row.update(connected_endpoints=c, total_endpoints=n, connectivity_pct=round(100*c/n, 2) if n else 100,
               tier0_violations=hard, tier1_violations=statute, via_count=audit.via_count,
               track_length_mm=audit.total_track_length_mm, overlap_pairs=len(audit.overlap_pairs),
               board_outline_violations=len(audit.out_of_board_comps)+len(audit.copper_out_of_board_violations),
               keepout_violations=len(audit.component_keepout_violations)+len(audit.copper_keepout_violations),
               pin_net_invariant=audit.pin_net_invariant)
    row["violation_counts"] = {
        key: len(value) for key, value in audit.model_dump().items()
        if value and (key.endswith("_violations") or key in
                      ("overlap_pairs", "out_of_board_comps", "invalid_copper_layers"))
    }


def evaluate(path, baseline, contract, row):
    physical_metrics(path, baseline, contract, row)
    row["validation_errors"] = LcedaCli().validate_file(path, lenient=True)["summary"]["error"]
    if row["arm"].startswith("L5") and not row["source_placement_preserved"]:
        raise RuntimeError("Fixed placement changed during round trip")
    if row["repour_ok"] is False:
        raise RuntimeError("Missing verified native copper rebuild")


METRICS = "connected_endpoints total_endpoints connectivity_pct tier0_violations tier1_violations via_count track_length_mm overlap_pairs board_outline_violations keepout_violations validation_errors repour_ok".split()


def publish(out, rows):
    (out / "comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# External comparison", "",
             "Wall includes staging through save and session close, excluding server reset and common evaluation. "
             "L7 CoOpt includes internal checks. Reference has no solve time. Missing values mean unavailable or inapplicable.",
             "Tier 1 includes disconnected endpoints. Outline and keepout count components plus copper. "
             "All scores use the resolved contract with bridge edge allowances and disabled pour simulation.",
             "L5 shares one cleared fixed placement per board. L7 starts at original poses. "
             "CoOpt derives rules before clearing copper internally. Native starts with copper cleared.",
             "Status describes execution, not design legality. Native job logs are in comparison.json. "
             "FreeRouting logs are in its run directory. The untouched reference is never repoured.",
             "Budgets apply to the routing or joint solve call. Native layout gets up to 40% of the joint budget. "
             "FreeRouting uses -mp 50 -l en. Native routing uses COMPLETION and KEEP."]
    modes = {r["board"]: r["l5_placement_mode"] for r in rows if r["arm"].startswith("L5")}
    lines += ["", "L5 placement mode by board", ""]
    lines.extend(f"- {board} — `{mode}`" for board, mode in modes.items())
    for level in ("L5", "L7"):
        lines += ["", "## "+level, "", "|Board|Arm|Status|Budget s|Endpoints|%|T0|T1|Vias|mm|Overlap|Outline|Keepout|Validation errors|Repour|Wall s|",
                  "|"+"---|"*16]
        for r in rows:
            if not r["arm"].startswith((level, "reference")):
                continue
            values = [r[k] for k in ("board","arm","status","budget_s")]
            values += [f"{r['connected_endpoints']}/{r['total_endpoints']}" if r["total_endpoints"] is not None else None]
            values += [r[k] for k in METRICS[2:]+["wall_s"]]
            lines.append("|"+"|".join("—" if v is None else str(round(v, 3) if isinstance(v,float) else v)
                                      for v in values)+"|")
    lines += ["", "## Diagnostics", ""]
    for r in rows:
        notes = []
        if r.get("solve_status"):
            notes.append("Rust " + r["solve_status"])
        if r.get("router_s") is not None:
            notes.append(f"router or native jobs {r['router_s']} s")
        if "ses_generated" in r:
            notes.append(f"SES generated = {r['ses_generated']}")
        if r.get("violation_counts"):
            notes.append(", ".join(f"{k}={v}" for k, v in r["violation_counts"].items()))
        if "short_violations" in r:
            notes.append(f"shorts={r['short_violations']}, min_clr={r['min_clearance_mm']}mm")
        if r.get("error"):
            notes.append(r["error"])
        if notes:
            lines.append(f"- {r['board']} {r['arm']} — " + " · ".join(notes))
    (out / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(name, args, rows):
    project = ROOT / "benchmarks/boards" / name / (name+".eprj3")
    source = load_board_v2(project)
    contract, _ = resolve_contract_v2(source)
    contract.spatial_locks = contract_v1_to_v2(source, derive_default_contract(_legacy_board(source))).spatial_locks
    pcb = resolve_project_files(project)["pcb_path"]
    root = Path(mkdtemp(prefix=name+"-", dir=args.out))
    cleared = root / "cleared.epcb2"
    writeback_v2(pcb, PlacementPlanV2.from_board(source), RoutingResultV2(), cleared,
                 replace_unlocked=True, clear_unlocked_fills=True)
    baseline = load_board_v2(cleared)
    if poses(source) != poses(baseline):
        raise RuntimeError("Clearing changed source placement")
    l5_placement = PlacementPlanV2.from_board(source)
    l5_mode = "original_fixed"
    l5_cleared, l5_baseline = cleared, baseline
    if (any(a.startswith("L5") for a in args.arms) and len(source.tracks) == 0
            and audit_board_v2(source, contract=contract).overlap_pairs):
        from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2

        l5_placement = CPSATPlacementEngineV2().place(PlacementRequestV2(board=source, contract=contract))
        if audit_board_v2(source, l5_placement, contract=contract).overlap_pairs:
            raise ValueError("Fixed reference placement still contains overlaps")
        l5_mode = "legalized_fixed_reference"
        l5_cleared = root / "l5_cleared.epcb2"
        writeback_v2(pcb, l5_placement, RoutingResultV2(), l5_cleared,
                     replace_unlocked=True, clear_unlocked_fills=True)
        l5_baseline = load_board_v2(l5_cleared)
        if audit_board_v2(l5_baseline, contract=contract).overlap_pairs:
            raise ValueError("Overlaps after fixed placement writeback")
    for arm in args.arms:
        ref = arm == ARMS[0]
        fixed = arm.startswith("L5")
        initial = l5_cleared if fixed else cleared
        use_cleared = not ref and arm != "L7_coopt_v2"
        big = name == BOARDS[2]
        budget = None if ref else (180 if big else 45 if arm.startswith("L7") else 30)
        folder = root / arm
        row = dict.fromkeys(METRICS)
        row.update(board=name, arm=arm, budget_s=budget, status="ok", wall_s=None,
                   run_dir=str(root if ref else folder), has_pours=b'"type":"POUR"' in cleared.read_bytes(),
                   l5_placement_mode=l5_mode if fixed else None,
                   cleared_sha256=hashlib.sha256(initial.read_bytes()).hexdigest() if use_cleared else None)
        print(name, arm, flush=True)
        if big:
            stop()
        try:
            path = pcb
            if not ref:
                start = monotonic()
                try:
                    copy = folder / "project" / project.name
                    shutil.copytree(project.parent, copy.parent)
                    if use_cleared:
                        shutil.copyfile(initial, resolve_project_files(copy)["pcb_path"])
                    path = solve(copy, folder, source, l5_placement, contract, args.freerouting_exe, row)
                finally:
                    row["wall_s"] = round(monotonic()-start, 3)
            if path:
                evaluate(path, l5_baseline if fixed else baseline, contract, row)
        except Exception as exc:
            timeout = isinstance(exc, subprocess.TimeoutExpired) or "timed out" in str(exc)
            row.update(status="timeout" if timeout else "error", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(row["status"], row.get("connected_endpoints"), str(row.get("error",""))[:500], flush=True)
        publish(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", nargs="+", choices=BOARDS, default=BOARDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--freerouting-exe", type=Path, default=FREE)
    parser.add_argument("--out", type=Path, default=BASE / "external_comparison")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.freerouting_exe = args.freerouting_exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for name in args.boards:
            run(name, args, rows)
    finally:
        stop()


if __name__ == "__main__":
    main()
