"""Render pack selector data into a standalone HTML document."""

import json
from pathlib import Path
from typing import Any

_TEMPLATE = Path(__file__).with_name("templates") / "pack_selector.html"
_FALLBACK = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Hardware Pack Selector</title></head>
<body><script id="cpco-selector-data" type="application/json">__CPCO_SELECTOR_DATA__</script></body>
</html>
"""
_SCRIPT_ESCAPES = str.maketrans({
    "<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029",
})


def render_pack_selector_html(payload: dict[str, Any], output_path: str | Path | None = None) -> str:
    """Inject JSON into the selector template and optionally write the result."""
    template = _TEMPLATE.read_text(encoding="utf-8") if _TEMPLATE.is_file() else _FALLBACK
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).translate(_SCRIPT_ESCAPES)
    html = template.replace("__CPCO_SELECTOR_DATA__", data)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html
