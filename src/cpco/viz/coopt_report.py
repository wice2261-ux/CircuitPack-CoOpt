"""Render the co-optimization report and its embedded JSON payload."""

import json
from pathlib import Path
from typing import Any

from .pack_selector import _SCRIPT_ESCAPES

_TEMPLATE = Path(__file__).with_name("templates") / "coopt_report.html"
_FALLBACK = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Co-Optimization Report</title></head>
<body><h1>Co-Optimization Report</h1>
<script id="cpco-report-data" type="application/json">__CPCO_REPORT_DATA__</script>
</body>
</html>
"""


def render_coopt_report_html(payload: dict[str, Any], output_path: str | Path | None = None) -> str:
    """Inject report JSON into the template and optionally save the HTML."""
    template = _TEMPLATE.read_text(encoding="utf-8") if _TEMPLATE.is_file() else _FALLBACK
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).translate(_SCRIPT_ESCAPES)
    html = template.replace("__CPCO_REPORT_DATA__", data)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html
