"""Run the selected M4 acceptance cases and publish their results."""

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

CASES = {
    1: "case1_imu_coopt",
    2: "case2_hwpack_roundtrip",
    3: "case3_congestion_recovery",
    4: "case4_spi_plugin_benchmark",
}


def parse_cases(value: str) -> list[int]:
    try:
        cases = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated case numbers 1–4") from exc
    if set(cases) - CASES.keys() or len(cases) != len(set(cases)):
        raise argparse.ArgumentTypeError("Choose distinct case numbers from 1–4")
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=parse_cases, default=list(CASES), metavar="1,2,3,4")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work_temp" / "acceptance")
    parser.add_argument("--no-validate", action="store_true", help="Skip JLCEDA Pro format validation")
    parser.add_argument("--json", action="store_true", help="Print a JSON summary")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for number in args.cases:
        name = CASES[number]
        entry = {"case": number, "name": name}
        try:
            module = importlib.import_module(f"benchmarks.cases.{name}")
            result = module.run(out_dir / name, validate=not args.no_validate)
            entry.update(passed=True, result=result)
        except Exception as exc:
            detail = str(exc) or traceback.extract_tb(exc.__traceback__)[-1].line
            entry.update(passed=False, error=f"{type(exc).__name__}: {detail}")
        results.append(entry)

    summary = {"passed": all(entry["passed"] for entry in results), "cases": results}
    encoded = json.dumps(summary, indent=2) + "\n"
    (out_dir / "acceptance_summary.json").write_text(encoded, encoding="utf-8")
    if args.json:
        print(encoded, end="")
    else:
        print(f"{'Case':<34} Result")
        for entry in results:
            status = "PASS" if entry["passed"] else f"FAIL  {entry['error']}"
            print(f"{entry['name']:<34} {status}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
