"""EasyEDA folder projects, lossless streams, and the desktop CLI bridge."""

from .cli_bridge import LcedaCli, LcedaCliError
from .drc_bridge import DrcReport, DrcViolation, run_pcb_drc, summarize_native_drc
from .reader import load_board, resolve_project_files
from .sch_to_pcb import create_blank_pcb_from_schematic
from .stream import RecordStream, StreamRecord
from .writer import apply_placement_to_epcb2, apply_routing_to_epcb2

__all__ = [
    "LcedaCli", "LcedaCliError", "RecordStream", "StreamRecord", "load_board", "resolve_project_files",
    "apply_placement_to_epcb2", "apply_routing_to_epcb2",
    "create_blank_pcb_from_schematic",
    "DrcReport", "DrcViolation", "run_pcb_drc", "summarize_native_drc",
]
