"""Inject benchmark data into the optional HTML template."""

import json
from pathlib import Path
from typing import Any

from .pack_selector import _SCRIPT_ESCAPES

_TEMPLATE = Path(__file__).with_name("templates") / "benchmark_report.html"
_FALLBACK = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Engine Benchmark</title></head>
<body><h1>Engine Benchmark</h1>
<pre id="summary"></pre>
<script id="cpco-benchmark-data" type="application/json">__CPCO_BENCHMARK_DATA__</script>
<script>
const data = JSON.parse(document.getElementById("cpco-benchmark-data").textContent);
document.getElementById("summary").textContent = [
    data.project_name, "Winner · " + data.winner_label,
    ...data.entries.map(entry => entry.label + " · " + entry.best_score.toFixed(2))
].join("\\n");
</script></body>
</html>
"""


def render_benchmark_report_html(payload: dict[str, Any], output_path: str | Path | None = None) -> str:
    """Render benchmark data inside the template and optionally save the HTML."""
    template = _TEMPLATE.read_text(encoding="utf-8") if _TEMPLATE.is_file() else _FALLBACK
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).translate(_SCRIPT_ESCAPES)
    html = template.replace("__CPCO_BENCHMARK_DATA__", data)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html
