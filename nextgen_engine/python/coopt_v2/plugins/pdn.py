"""PDN / DC IR-drop, current-density, and IPC-2152 trace temperature-rise plugin."""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any

import numpy as np

from ..protocol.board import BoardIRv2, TrackV2, ViaV2
from ..protocol.constraints import Contractv2
from .base import AnalysisPlugin, PluginEvidenceLevel, PluginResult, comp_lookup, pad_world_xy, pose_map, tracks_and_vias
from .impedance import extract_confirmed_stackup

CU_RHO_20C_OHM_MM = 1.68e-5      # 1.68e-8 ohm*m = 1.68e-5 ohm*mm
CU_TEMP_COEFF_PER_C = 0.00393    # Copper temperature coefficient (1/°C)
MM2_TO_MIL2 = 1.0 / (0.0254**2)
DEFAULT_PLATING_MM = 0.025       # Standard 25 um via barrel plating


def copper_resistivity_ohm_mm(temp_c: float) -> float:
    return CU_RHO_20C_OHM_MM * (1.0 + CU_TEMP_COEFF_PER_C * (temp_c - 20.0))


def ipc2152_temp_rise_c(current_a: float, area_mm2: float, *, internal: bool = False) -> float:
    """IPC-2152 / IPC-2221 steady-state trace temperature rise estimate (°C)."""
    if current_a <= 0 or area_mm2 <= 0:
        return 0.0
    k = 0.024 if internal else 0.048
    area_mil2 = area_mm2 * MM2_TO_MIL2
    denom = k * (area_mil2**0.725)
    if denom <= 0:
        return 0.0
    return (current_a / denom) ** (1.0 / 0.44)


def _point_to_seg_proj(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
    """Return (param_t in [0,1], distance_mm) from point to segment."""
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return 0.0, math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    cx, cy = x0 + t * dx, y0 + t * dy
    return t, math.hypot(px - cx, py - cy)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class PdnPlugin(AnalysisPlugin):
    """Nodal DC IR-drop, current-density, and via current analyzer for power nets."""

    @property
    def name(self) -> str:
        return "pdn"

    @property
    def domain(self) -> str:
        return "pdn"

    @property
    def evidence_level(self) -> PluginEvidenceLevel:
        return "MODEL_BASED_ESTIMATE"

    def analyze(
        self,
        board: BoardIRv2,
        *,
        contract: Contractv2 | None = None,
        placement: Any | None = None,
        routing: Any | None = None,
        **options: Any,
    ) -> PluginResult:
        tracks, vias = tracks_and_vias(board, routing)
        poses = pose_map(board, placement)
        _, by_ref = comp_lookup(board.components)

        ambient_temp_c = float(options.get("ambient_temp_c", 25.0))
        max_ir_drop_mv = float(options.get("max_ir_drop_mv", 50.0))
        max_temp_rise_c = float(options.get("max_temp_rise_c", 20.0))
        nominal_voltage_v = options.get("nominal_voltage_v")
        plating_mm = float(options.get("via_plating_mm", DEFAULT_PLATING_MM))
        contact_tol_mm = float(options.get("contact_tol_mm", 0.05))

        assumptions: list[str] = [
            f"Copper resistivity at {ambient_temp_c:.1f}°C uses rho_20=1.68e-8 ohm*m, alpha=0.00393/°C.",
            f"Via barrel resistance assumes plating thickness {plating_mm:.3f} mm.",
            "Trace temperature rise uses IPC-2152 / IPC-2221 empirical power-law approximation.",
        ]
        unknowns: list[str] = []

        # Resolve copper thickness & board thickness from option -> confirmed stackup -> defaults.
        cu_opt = options.get("copper_thickness_mm")
        confirmed_stackup, _ = extract_confirmed_stackup(board, options.get("confirmed_stackup"))
        layer_cu_thickness: dict[int, float] = {}
        if cu_opt is not None:
            default_cu_mm = float(cu_opt)
            assumptions.append(f"Using caller-supplied copper thickness {default_cu_mm:.4f} mm.")
        elif confirmed_stackup is not None:
            for ls in confirmed_stackup.layers:
                layer_cu_thickness[ls.layer_id] = ls.copper_thickness_mm
            default_cu_mm = confirmed_stackup.layers[0].copper_thickness_mm
            assumptions.append("Using copper thickness from confirmed stackup.")
        else:
            default_cu_mm = 0.035
            assumptions.append("assumed_1oz_copper_0.035mm")

        board_thickness_mm = float(
            options.get(
                "board_thickness_mm",
                confirmed_stackup.board_thickness_mm if confirmed_stackup is not None else 1.6,
            )
        )
        if options.get("board_thickness_mm") is None and confirmed_stackup is None:
            assumptions.append("assumed_board_thickness_1.6mm")

        # Build analysis jobs from explicit options or contract.power_branches.
        jobs: list[dict[str, Any]] = []
        opt_net = options.get("net")
        opt_source = options.get("source_ref")
        opt_sinks: dict[str, float] | None = options.get("sink_currents_a")

        if opt_source or opt_sinks is not None:
            if not opt_source:
                unknowns.append("missing_source_ref")
            if not opt_sinks:
                unknowns.append("missing_sink_currents_a")
            if opt_net and opt_source and opt_sinks:
                jobs.append({
                    "net": str(opt_net),
                    "source_ref": str(opt_source),
                    "sink_currents_a": {str(k): float(v) for k, v in opt_sinks.items() if float(v) > 0},
                    "nominal_voltage_v": nominal_voltage_v,
                })
            elif not opt_net and opt_source and opt_sinks:
                # Infer power net shared by source_ref and sinks if unambiguous.
                src_comp = by_ref.get(str(opt_source))
                if src_comp is not None:
                    src_nets = {p.net for p in src_comp.pads if p.net}
                    sink_nets: set[str] = set()
                    for s_ref in opt_sinks:
                        sc = by_ref.get(str(s_ref))
                        if sc is not None:
                            sink_nets.update(p.net for p in sc.pads if p.net)
                    common = sorted(src_nets & sink_nets)
                    if len(common) == 1:
                        jobs.append({
                            "net": common[0],
                            "source_ref": str(opt_source),
                            "sink_currents_a": {str(k): float(v) for k, v in opt_sinks.items() if float(v) > 0},
                            "nominal_voltage_v": nominal_voltage_v,
                        })
                    else:
                        unknowns.append("ambiguous_or_missing_pdn_net")
        elif contract is not None and contract.power_branches:
            for branch in contract.power_branches:
                if opt_net and branch.net != opt_net:
                    continue
                if branch.current_a is None or branch.current_a <= 0:
                    unknowns.append(f"missing_current_a:{branch.net}")
                    continue
                per_sink = float(branch.current_a) / max(len(branch.sink_refs), 1)
                jobs.append({
                    "net": branch.net,
                    "source_ref": branch.source_ref,
                    "sink_currents_a": {ref: per_sink for ref in branch.sink_refs},
                    "nominal_voltage_v": nominal_voltage_v,
                })
        else:
            unknowns.append("missing_pdn_source_and_currents")

        if not jobs:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=assumptions,
                unknowns=unknowns or ["no_solvable_pdn_jobs"],
                metrics={"job_count": 0},
                items=[],
            )

        rho = copper_resistivity_ohm_mm(ambient_temp_c)
        outer_layers = {board.active_copper_layers[0], board.active_copper_layers[-1]} if board.active_copper_layers else {1, 2}

        tracks_by_net: dict[str, list[TrackV2]] = defaultdict(list)
        vias_by_net: dict[str, list[ViaV2]] = defaultdict(list)
        for tr in tracks:
            if tr.net:
                tracks_by_net[tr.net].append(tr)
        for v in vias:
            if v.net:
                vias_by_net[v.net].append(v)

        items: list[dict[str, Any]] = []
        worst_ir_drop_mv = 0.0
        worst_current_density = 0.0
        worst_temp_rise_c = 0.0
        worst_via_current_a = 0.0
        all_passed = True

        for job in jobs:
            net = job["net"]
            src_ref = job["source_ref"]
            sinks: dict[str, float] = job["sink_currents_a"]
            nom_v = job.get("nominal_voltage_v")

            net_tracks = tracks_by_net.get(net, [])
            net_vias = vias_by_net.get(net, [])
            src_comp = by_ref.get(src_ref)
            if src_comp is None:
                unknowns.append(f"unresolved_source_ref:{src_ref}")
                all_passed = False
                items.append({
                    "net": net,
                    "source_ref": src_ref,
                    "passed": False,
                    "disconnected_sinks": list(sinks),
                })
                continue

            # Collect terminal points (layer_id, x, y, label) for source and sinks.
            terminal_pts: list[tuple[int, float, float, str, str]] = []  # (layer, x, y, kind, ref)
            src_layers_set = set(board.active_copper_layers) if board.active_copper_layers else {1}
            for pad in src_comp.pads:
                if pad.net != net:
                    continue
                px, py = pad_world_xy(pad, poses[src_comp.id])
                layers = pad.layer_ids if pad.layer_ids else (list(src_layers_set) if pad.is_through_hole else [pad.layer_id])
                for lid in layers:
                    terminal_pts.append((int(lid), px, py, "source", src_ref))

            sink_comps_found: dict[str, bool] = {}
            for s_ref in sinks:
                sc = by_ref.get(s_ref)
                if sc is None:
                    unknowns.append(f"unresolved_sink_ref:{s_ref}")
                    sink_comps_found[s_ref] = False
                    continue
                s_pads = [p for p in sc.pads if p.net == net]
                sink_comps_found[s_ref] = bool(s_pads)
                if not s_pads:
                    unknowns.append(f"sink_missing_net_pad:{s_ref}:{net}")
                    continue
                for pad in s_pads:
                    px, py = pad_world_xy(pad, poses[sc.id])
                    layers = pad.layer_ids if pad.layer_ids else (list(src_layers_set) if pad.is_through_hole else [pad.layer_id])
                    for lid in layers:
                        terminal_pts.append((int(lid), px, py, "sink", s_ref))

            # Collect raw anchor points per layer for splitting T-junctions accurately.
            anchors_by_layer: dict[int, list[tuple[float, float]]] = defaultdict(list)
            for tr in net_tracks:
                anchors_by_layer[tr.layer_id].append((tr.start_x_mm, tr.start_y_mm))
                anchors_by_layer[tr.layer_id].append((tr.end_x_mm, tr.end_y_mm))
            for v in net_vias:
                v_layers = v.layer_ids if v.layer_ids else list(src_layers_set)
                for lid in v_layers:
                    anchors_by_layer[int(lid)].append((v.x_mm, v.y_mm))
            for lid, px, py, _, _ in terminal_pts:
                anchors_by_layer[lid].append((px, py))

            # Assign integer node IDs using coordinate quantization + union-find for proximity contact.
            node_coords: list[tuple[int, float, float]] = []
            node_by_key: dict[tuple[int, int, int], int] = {}
            uf = _UnionFind()

            def _get_node(lid: int, x: float, y: float) -> int:
                key = (lid, round(x / 0.01), round(y / 0.01))
                existing = node_by_key.get(key)
                if existing is not None:
                    return existing
                idx = len(node_coords)
                node_coords.append((lid, x, y))
                node_by_key[key] = idx
                uf.find(idx)
                return idx

            # Split tracks at any anchor lying strictly inside the segment (within contact_tol_mm).
            edges: list[dict[str, Any]] = []
            for tr in net_tracks:
                x0, y0, x1, y1 = tr.start_x_mm, tr.start_y_mm, tr.end_x_mm, tr.end_y_mm
                seg_total_len = math.hypot(x1 - x0, y1 - y0)
                if seg_total_len <= 1e-9:
                    continue
                t_vals = {0.0, 1.0}
                tol = max(contact_tol_mm, 0.5 * tr.width_mm)
                for ax, ay in anchors_by_layer.get(tr.layer_id, ()):
                    t, dist = _point_to_seg_proj(ax, ay, x0, y0, x1, y1)
                    if dist <= tol and 1e-4 < t < 1.0 - 1e-4:
                        t_vals.add(round(t, 6))
                sorted_t = sorted(t_vals)
                t_cu = layer_cu_thickness.get(tr.layer_id, default_cu_mm)
                area_mm2 = tr.width_mm * t_cu
                is_internal = tr.layer_id not in outer_layers
                for ta, tb in zip(sorted_t, sorted_t[1:]):
                    pa = (x0 + ta * (x1 - x0), y0 + ta * (y1 - y0))
                    pb = (x0 + tb * (x1 - x0), y0 + tb * (y1 - y0))
                    seg_len = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                    if seg_len <= 1e-7:
                        continue
                    r_ohm = rho * seg_len / area_mm2
                    u = _get_node(tr.layer_id, pa[0], pa[1])
                    v = _get_node(tr.layer_id, pb[0], pb[1])
                    edges.append({
                        "kind": "track",
                        "u": u,
                        "v": v,
                        "r_ohm": r_ohm,
                        "area_mm2": area_mm2,
                        "internal": is_internal,
                        "layer_id": tr.layer_id,
                    })

            # Add via barrel edges connecting stacked layers spanned by each via.
            for v in net_vias:
                v_layers = sorted(set(v.physical_drill_span or v.layer_ids or list(src_layers_set)))
                if len(v_layers) < 2:
                    continue
                drill = max(float(v.drill_mm), 0.05)
                barrel_area = math.pi * drill * plating_mm
                span_h = board_thickness_mm * (len(v_layers) - 1) / max(len(src_layers_set) - 1, 1)
                r_step = rho * (span_h / (len(v_layers) - 1)) / barrel_area
                prev_node = _get_node(v_layers[0], v.x_mm, v.y_mm)
                for lid in v_layers[1:]:
                    cur_node = _get_node(int(lid), v.x_mm, v.y_mm)
                    edges.append({
                        "kind": "via",
                        "u": prev_node,
                        "v": cur_node,
                        "r_ohm": max(r_step, 1e-9),
                        "via_id": v.id,
                    })
                    prev_node = cur_node

            # Register terminal nodes and merge nodes within contact_tol_mm on same layer.
            src_raw_nodes: list[int] = []
            sink_raw_nodes: dict[str, list[int]] = defaultdict(list)
            for lid, px, py, kind, ref in terminal_pts:
                nid = _get_node(lid, px, py)
                if kind == "source":
                    src_raw_nodes.append(nid)
                else:
                    sink_raw_nodes[ref].append(nid)

            nodes_per_layer: dict[int, list[int]] = defaultdict(list)
            for idx, (lid, _, _) in enumerate(node_coords):
                nodes_per_layer[lid].append(idx)
            for lid, nlist in nodes_per_layer.items():
                for i in range(len(nlist)):
                    ni = nlist[i]
                    _, xi, yi = node_coords[ni]
                    for j in range(i + 1, len(nlist)):
                        nj = nlist[j]
                        _, xj, yj = node_coords[nj]
                        if math.hypot(xi - xj, yi - yj) <= contact_tol_mm:
                            uf.union(ni, nj)

            # Map canonical nodes.
            canon_map: dict[int, int] = {}

            def _canon(nid: int) -> int:
                root = uf.find(nid)
                if root not in canon_map:
                    canon_map[root] = len(canon_map)
                return canon_map[root]

            src_nodes = sorted({_canon(n) for n in src_raw_nodes})
            sink_nodes = {ref: sorted({_canon(n) for n in nlist}) for ref, nlist in sink_raw_nodes.items()}
            c_edges = [
                {**e, "u": _canon(e["u"]), "v": _canon(e["v"])}
                for e in edges
                if _canon(e["u"]) != _canon(e["v"])
            ]

            adj: dict[int, list[int]] = defaultdict(list)
            for e in c_edges:
                adj[e["u"]].append(e["v"])
                adj[e["v"]].append(e["u"])

            # BFS from source nodes to find reachable subgraph.
            reachable: set[int] = set(src_nodes)
            q: deque[int] = deque(src_nodes)
            while q:
                cur = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt not in reachable:
                        reachable.add(nxt)
                        q.append(nxt)

            disconnected_sinks: list[str] = []
            connected_sinks: dict[str, list[int]] = {}
            for s_ref in sinks:
                nlist = [n for n in sink_nodes.get(s_ref, ()) if n in reachable]
                if not nlist:
                    disconnected_sinks.append(s_ref)
                else:
                    connected_sinks[s_ref] = nlist

            if disconnected_sinks:
                for ds in disconnected_sinks:
                    unknowns.append(f"disconnected_sink:{net}:{ds}")

            # Assemble nodal conductance matrix on reachable non-source nodes.
            src_set = set(src_nodes)
            unknown_nodes = sorted(reachable - src_set)
            node_idx = {nid: i for i, nid in enumerate(unknown_nodes)}
            n_unk = len(unknown_nodes)
            voltages: dict[int, float] = {s: 0.0 for s in src_set}  # Drop ΔV relative to source

            if n_unk > 0 and connected_sinks:
                g_mat = np.zeros((n_unk, n_unk), dtype=np.float64)
                i_vec = np.zeros(n_unk, dtype=np.float64)

                for e in c_edges:
                    u, v = e["u"], e["v"]
                    if u not in reachable or v not in reachable:
                        continue
                    g = 1.0 / max(float(e["r_ohm"]), 1e-12)
                    iu = node_idx.get(u)
                    iv = node_idx.get(v)
                    if iu is not None:
                        g_mat[iu, iu] += g
                    if iv is not None:
                        g_mat[iv, iv] += g
                    if iu is not None and iv is not None:
                        g_mat[iu, iv] -= g
                        g_mat[iv, iu] -= g

                # Inject sink currents (split evenly across connected pads of the sink component).
                for s_ref, nlist in connected_sinks.items():
                    non_src = [n for n in nlist if n in node_idx]
                    if not non_src:
                        continue
                    i_each = sinks[s_ref] / len(non_src)
                    for nid in non_src:
                        i_vec[node_idx[nid]] += i_each

                try:
                    v_sol = np.linalg.solve(g_mat, i_vec)
                except np.linalg.LinAlgError:
                    v_sol, *_ = np.linalg.lstsq(g_mat, i_vec, rcond=None)
                for nid, idx in node_idx.items():
                    voltages[nid] = float(v_sol[idx])

            # Per-sink IR drops.
            sink_drops: list[dict[str, Any]] = []
            job_max_drop_mv = 0.0
            for s_ref, cur_a in sinks.items():
                if s_ref in disconnected_sinks:
                    sink_drops.append({
                        "sink_ref": s_ref,
                        "current_a": round(cur_a, 4),
                        "connected": False,
                        "ir_drop_mv": None,
                        "drop_pct": None,
                    })
                    continue
                nlist = connected_sinks[s_ref]
                drop_v = max(voltages.get(n, 0.0) for n in nlist)
                drop_mv = max(0.0, drop_v * 1000.0)
                job_max_drop_mv = max(job_max_drop_mv, drop_mv)
                drop_pct = (drop_v / float(nom_v) * 100.0) if (nom_v is not None and float(nom_v) > 0) else None
                sink_drops.append({
                    "sink_ref": s_ref,
                    "current_a": round(cur_a, 4),
                    "connected": True,
                    "ir_drop_mv": round(drop_mv, 4),
                    "drop_pct": round(drop_pct, 4) if drop_pct is not None else None,
                })

            # Per-segment current density, IPC-2152 temperature rise, and via current.
            job_max_j = 0.0
            job_max_dt = 0.0
            job_max_via_i = 0.0
            for e in c_edges:
                u, v = e["u"], e["v"]
                if u not in voltages or v not in voltages:
                    continue
                i_branch = abs(voltages[u] - voltages[v]) / max(float(e["r_ohm"]), 1e-12)
                if e["kind"] == "track":
                    j_val = i_branch / e["area_mm2"]
                    dt_val = ipc2152_temp_rise_c(i_branch, e["area_mm2"], internal=e["internal"])
                    job_max_j = max(job_max_j, j_val)
                    job_max_dt = max(job_max_dt, dt_val)
                else:
                    job_max_via_i = max(job_max_via_i, i_branch)

            worst_ir_drop_mv = max(worst_ir_drop_mv, job_max_drop_mv)
            worst_current_density = max(worst_current_density, job_max_j)
            worst_temp_rise_c = max(worst_temp_rise_c, job_max_dt)
            worst_via_current_a = max(worst_via_current_a, job_max_via_i)

            job_passed = (
                not disconnected_sinks
                and job_max_drop_mv <= max_ir_drop_mv
                and job_max_dt <= max_temp_rise_c
            )
            all_passed = all_passed and job_passed
            items.append({
                "net": net,
                "source_ref": src_ref,
                "max_ir_drop_mv": round(job_max_drop_mv, 4),
                "max_ir_drop_limit_mv": max_ir_drop_mv,
                "max_current_density_a_per_mm2": round(job_max_j, 4),
                "estimated_temp_rise_c": round(job_max_dt, 4),
                "max_temp_rise_limit_c": max_temp_rise_c,
                "max_via_current_a": round(job_max_via_i, 4),
                "disconnected_sinks": disconnected_sinks,
                "sinks": sink_drops,
                "passed": job_passed,
            })

        return PluginResult(
            plugin_name=self.name,
            plugin_version=self.version,
            domain=self.domain,
            evidence_level=self.evidence_level,
            passed=all_passed,
            assumptions=assumptions,
            unknowns=unknowns,
            metrics={
                "job_count": len(items),
                "worst_ir_drop_mv": round(worst_ir_drop_mv, 4),
                "worst_current_density_a_per_mm2": round(worst_current_density, 4),
                "worst_estimated_temp_rise_c": round(worst_temp_rise_c, 4),
                "worst_via_current_a": round(worst_via_current_a, 4),
                "ambient_temp_c": ambient_temp_c,
                "copper_thickness_mm": default_cu_mm,
                "board_thickness_mm": board_thickness_mm,
            },
            items=items,
        )
