"""HTML rendering hooks."""

from .benchmark_report import render_benchmark_report_html
from .coopt_report import render_coopt_report_html
from .pack_selector import render_pack_selector_html

__all__ = ["render_benchmark_report_html", "render_coopt_report_html", "render_pack_selector_html"]
