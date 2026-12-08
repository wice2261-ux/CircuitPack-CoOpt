import sys

import pytest

from cpco.ir import BoardIR, ConstraintContract
from cpco.spi import (
    EngineError, PlacementRequest, RoutingRequest, SubprocessPlacementEngine,
    SubprocessRoutingEngine, load_placement_engine, load_routing_engine,
)


@pytest.fixture
def placement_request():
    board = BoardIR(project_name="PCB 测试", components=[{
        "id": "u", "designator": "U1", "x_mm": 1.27, "layer": "BOTTOM",
    }])
    return PlacementRequest(board=board, contract=ConstraintContract(), iteration=3)


def test_python_plugin_loading(placement_request):
    placer = load_placement_engine("cpco.spi:IdentityPlacementEngine")
    router = load_routing_engine("cpco.spi:PassthroughRoutingEngine")
    plan = placer.place(placement_request)
    assert plan.engine_name == placer.name
    assert plan.poses[0].layer == "BOTTOM"
    assert plan.poses[0].x_mm == 1.27
    assert plan.iteration == 3
    request = RoutingRequest(board=placement_request.board, placement=plan,
                             contract=placement_request.contract, iteration=3)
    assert router.route(request).feedback.iteration == 3
    with pytest.raises(ValueError, match="RoutingEngine"):
        load_routing_engine("cpco.spi:IdentityPlacementEngine")


@pytest.fixture
def external_engine(tmp_path):
    script = tmp_path / "dummy engine.py"
    script.write_text(
        """import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode")
parser.add_argument("--input", type=Path)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
req = json.loads(args.input.read_bytes() if args.input else sys.stdin.buffer.read())
assert req["board"]["project_name"] == "PCB 测试"
if args.mode == "place":
    comp = req["board"]["components"][0]
    out = {"engine_name": "dummy", "iteration": req["iteration"], "poses": [
        {"comp_id": comp["id"], "x_mm": comp["x_mm"] + 1, "y_mm": 0, "angle_deg": 90}
    ]}
else:
    assert req["placement"]["poses"][0]["angle_deg"] == 90
    out = {"result": {"engine_name": "dummy"}, "feedback": {
        "iteration": req["iteration"], "notes": ["完成"], "routed_ratio": 0.75
    }}
data = json.dumps(out, ensure_ascii=False).encode("utf-8")
if args.output:
    args.output.write_bytes(data)
else:
    sys.stdout.buffer.write(data)
""",
        encoding="utf-8",
    )
    return script


@pytest.mark.parametrize("input_file,output_file", [(False, False), (True, True),
                                                  (True, False), (False, True)])
def test_subprocess_json_bridge(placement_request, external_engine, input_file, output_file):
    options = []
    if input_file:
        options.extend(["--input", "{input}"])
    if output_file:
        options.extend(["--output={output}"])
    cmd = [sys.executable, str(external_engine), "place", *options]
    plan = SubprocessPlacementEngine(cmd).place(placement_request)
    assert plan.poses[0].x_mm == pytest.approx(2.27)
    request = RoutingRequest(board=placement_request.board, placement=plan,
                             contract=placement_request.contract, iteration=5)
    cmd = [sys.executable, str(external_engine), "route", *options]
    output = SubprocessRoutingEngine(cmd).route(request)
    assert output.feedback.notes == ["完成"]
    assert output.feedback.routed_ratio == 0.75
    assert output.feedback.iteration == 5


def test_command_spec_supports_quoted_paths(placement_request, external_engine):
    engine = load_placement_engine(f'cmd:"{sys.executable}" "{external_engine}" place')
    assert engine.place(placement_request).engine_name == "dummy"


@pytest.mark.parametrize(("code", "message", "timeout"), [
    ("import sys; sys.exit('engine failed')", "engine failed", 10),
    ("print('not JSON')", "invalid PlacementPlan", 10),
    ("import time; time.sleep(3)", "timed out", 0.5),
])
def test_engine_errors(placement_request, code, message, timeout):
    engine = SubprocessPlacementEngine([sys.executable, "-c", code], timeout=timeout)
    with pytest.raises(EngineError, match=message):
        engine.place(placement_request)
