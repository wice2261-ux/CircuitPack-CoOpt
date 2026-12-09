"""Tests for the single-file interactive HTML hardware-pack selector."""

import json
import re
import shutil
import subprocess
from pathlib import Path

from cpco.viz import render_pack_selector_html


def test_render_pack_selector_uses_template_and_escapes_script_payload(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "project_name": "Demo<Board>&1",
        "project_path": "demo/Demo.eprj3",
        "copper_layer_count": 4,
        "board_outline_bbox": {"min_x_mm": 0.0, "min_y_mm": 0.0, "max_x_mm": 40.0, "max_y_mm": 30.0},
        "keepouts": [],
        "diff_pairs": [],
        "components": [
            {
                "id": "c1",
                "designator": "U1",
                "package": "SOT-23-5",
                "value": "LDO</script>",
                "device_title": "TPS7A2033",
                "layer": "TOP",
                "layer_id": 1,
                "x_mm": 10.0,
                "y_mm": 12.0,
                "angle_deg": 0.0,
                "locked": False,
                "group_id": "",
                "courtyard_bbox": None,
                "pads": [],
                "module_id": "power-ldo-u1",
            }
        ],
        "modules": [
            {
                "pack_id": "power-ldo-u1",
                "display_name": "LDO 电源模块",
                "category": "power",
                "description": "3.3V 稳压模块",
                "members": ["U1"],
                "core_members": ["U1"],
                "default_mode": "rigid",
                "ports": [{"net": "3V3", "role": "power_out", "direction": "power", "connected_members": ["U1"], "description": ""}],
                "internal_nets": [],
                "bom": [{"designator": "U1", "package": "SOT-23-5", "value": "LDO</script>", "device_title": "TPS7A2033", "role": "POWER_REGULATOR"}],
                "constraints": {"module_groups": [{"pack_id": "power-ldo-u1", "members": ["U1"], "mode": "rigid"}], "diff_pairs": [], "decoupling": [], "spatial_locks": [], "net_classes": []},
                "bbox_mm": None,
                "selected": True,
            }
        ],
    }

    out_html = tmp_path / "selector.html"
    html = render_pack_selector_html(payload, output_path=out_html)

    assert out_html.is_file()
    assert "CircuitPack-CoOpt · 开源硬件包导出勾选器" in html
    assert '<meta name="color-scheme" content="light dark">' in html
    assert '<dialog id="json-dialog"' in html
    assert "__CPCO_SELECTOR_DATA__" not in html
    assert "LDO</script>" not in html  # Must be escaped as \u003c/script\u003e inside JSON tag.

    match = re.search(r'<script id="cpco-selector-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["project_name"] == "Demo<Board>&1"
    assert parsed["components"][0]["value"] == "LDO</script>"

    if shutil.which("node"):
        scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", html, re.S)
        assert len(scripts) == 1
        js_file = tmp_path / "selector_check.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        result = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
