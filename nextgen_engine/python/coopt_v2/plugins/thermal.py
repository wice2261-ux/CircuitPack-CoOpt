"""Compact steady-state thermal resistance network plugin."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely.geometry import Point

from .._geometry import courtyard_world
from ..protocol.board import BoardIRv2
from ..protocol.constraints import Contractv2
from .base import AnalysisPlugin, PluginEvidenceLevel, PluginResult, comp_lookup, pose_map, tracks_and_vias

K_CU_W_PER_MM_K = 0.385       # 385 W/(m*K)
K_FR4_W_PER_MM_K = 0.0003     # 0.3 W/(m*K)
H_CONV_W_PER_MM2_K = 1.2e-5   # 12 W/(m^2*K) natural convection + radiation per surface
DEFAULT_PLATING_MM = 0.025
DEFAULT_THETA_JB_C_PER_W = 15.0
DEFAULT_THETA_BA_C_PER_W = 45.0
VIA_SPREADING_EFFICIENCY = 0.6


class ThermalPlugin(AnalysisPlugin):
    """Steady-state compact thermal network solver with copper spreading and via coupling."""

    @property
    def name(self) -> str:
        return "thermal"

    @property
    def domain(self) -> str:
        return "thermal"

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
        power_raw: dict[str, float] | None = options.get("power_w_by_ref")
        if not power_raw:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=[
                    "Compact steady-state thermal resistance network requires explicit component power dissipation."
                ],
                unknowns=["missing_power_dissipation"],
                metrics={"node_count": 0},
                items=[],
            )

        theta_ja_map: dict[str, float] = dict(options.get("theta_ja_by_ref") or {})
        theta_jb_map: dict[str, float] = dict(options.get("theta_jb_by_ref") or {})
        max_temp_map: dict[str, float] = dict(options.get("max_temp_c_by_ref") or {})
        ambient_temp_c = float(options.get("ambient_temp_c", 25.0))
        cu_thickness_mm = float(options.get("copper_thickness_mm", 0.035))
        board_thickness_mm = float(options.get("board_thickness_mm", 1.6))
        plating_mm = float(options.get("via_plating_mm", DEFAULT_PLATING_MM))
        spread_halo_mm = float(options.get("copper_spread_halo_mm", 3.0))
        via_halo_mm = float(options.get("via_halo_mm", 1.0))

        _, by_ref = comp_lookup(board.components)
        poses = pose_map(board, placement)
        _, vias = tracks_and_vias(board, routing)
        pours = [r for r in board.geometry_regions if r.kind == "copper_zone"]

        assumptions = [
            "Steady-state compact nodal thermal network G_th * dT_board = P (full 3D CFD requires an EXTERNAL_SIMULATION plugin).",
            f"Copper conductivity k_Cu=385 W/(m*K), FR4 k_FR4=0.3 W/(m*K), plating={plating_mm:.3f} mm, h_conv=12 W/(m^2*K)/side.",
            f"Assumed copper thickness {cu_thickness_mm:.3f} mm and board thickness {board_thickness_mm:.2f} mm.",
        ]
        unknowns: list[str] = []

        # Build canonical node set from power sources, thermal relations, monitored refs, and options.
        ordered_refs: list[str] = []
        seen_cids: set[str] = set()

        def _add_ref(ref: str) -> None:
            comp = by_ref.get(ref)
            if comp is None:
                key = f"unresolved_ref:{ref}"
                if key not in unknowns:
                    unknowns.append(key)
                return
            if comp.id not in seen_cids:
                seen_cids.add(comp.id)
                ordered_refs.append(comp.id)

        for ref in power_raw:
            _add_ref(ref)
        for ref in theta_ja_map:
            _add_ref(ref)
        for ref in theta_jb_map:
            _add_ref(ref)
        for ref in max_temp_map:
            _add_ref(ref)
        for ref in (options.get("comp_refs") or ()):
            _add_ref(ref)
        if contract is not None:
            for rel in contract.thermal_relations:
                for ref in (*rel.heat_source_refs, *rel.sensitive_refs):
                    _add_ref(ref)

        if not ordered_refs:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=assumptions,
                unknowns=unknowns or ["no_resolved_thermal_components"],
                metrics={"node_count": 0},
                items=[],
            )

        by_id = {c.id: c for c in board.components}
        n = len(ordered_refs)
        comps = [by_id[cid] for cid in ordered_refs]
        courtyards = [courtyard_world(c, poses[c.id]) for c in comps]

        def _lookup_val(mapping: dict[str, float], comp) -> float | None:
            if comp.designator in mapping:
                return float(mapping[comp.designator])
            if comp.id in mapping:
                return float(mapping[comp.id])
            return None

        # Effective in-plane PCB conductivity blending FR4 and copper planes.
        num_cu_planes = max(2, len(board.active_copper_layers))
        cu_frac = min(0.5, (num_cu_planes * cu_thickness_mm) / max(board_thickness_mm, 0.1))
        k_eff = K_FR4_W_PER_MM_K + cu_frac * K_CU_W_PER_MM_K

        g_mat = np.zeros((n, n), dtype=np.float64)
        p_vec = np.zeros(n, dtype=np.float64)
        node_meta: list[dict[str, Any]] = []

        for i, comp in enumerate(comps):
            p_w = _lookup_val(power_raw, comp) or 0.0
            p_vec[i] = max(0.0, p_w)

            shape = courtyards[i]
            pour_buf = shape.buffer(spread_halo_mm)
            pour_area_mm2 = sum(pour_buf.intersection(r.polygon).area for r in pours if pour_buf.intersects(r.polygon))

            via_buf = shape.buffer(via_halo_mm)
            nearby_vias = [v for v in vias if via_buf.covers(Point(v.x_mm, v.y_mm))]
            g_vias = 0.0
            for v in nearby_vias:
                drill = max(float(v.drill_mm), 0.1)
                barrel_area = math.pi * drill * plating_mm
                g_vias += K_CU_W_PER_MM_K * barrel_area / max(board_thickness_mm, 0.1)
            g_vias_eff = VIA_SPREADING_EFFICIENCY * g_vias

            theta_ja = _lookup_val(theta_ja_map, comp)
            theta_jb = _lookup_val(theta_jb_map, comp)
            if theta_jb is None:
                if theta_ja is not None:
                    theta_jb = 0.35 * theta_ja
                else:
                    theta_jb = DEFAULT_THETA_JB_C_PER_W

            if theta_ja is not None and theta_ja > theta_jb:
                r_base = theta_ja - theta_jb
            else:
                r_base = DEFAULT_THETA_BA_C_PER_W

            # Board-to-ambient conductance: package footprint base + copper pour convection (both faces) + thermal vias.
            g_spread = 2.0 * H_CONV_W_PER_MM2_K * pour_area_mm2
            g_amb = (1.0 / max(r_base, 0.1)) + g_spread + g_vias_eff
            g_mat[i, i] += g_amb

            node_meta.append({
                "comp_ref": comp.designator or comp.id,
                "comp_id": comp.id,
                "power_w": p_vec[i],
                "theta_jb": theta_jb,
                "pour_area_mm2": pour_area_mm2,
                "thermal_via_count": len(nearby_vias),
                "g_amb": g_amb,
                "max_temp_c": _lookup_val(max_temp_map, comp),
            })

        # Symmetric lateral PCB thermal coupling conductance between component pairs.
        for i in range(n):
            ci = courtyards[i]
            ai = max(ci.area, 1.0)
            for j in range(i + 1, n):
                cj = courtyards[j]
                aj = max(cj.area, 1.0)
                edge_dist = ci.distance(cj)
                center_dist = ci.centroid.distance(cj.centroid)
                d_eff = max(edge_dist + 0.5, 0.5 * center_dist, 0.5)
                w_couple = min(math.sqrt(ai), math.sqrt(aj))
                # In-plane conduction scaled inversely with separation distance.
                g_ij = k_eff * board_thickness_mm * max(w_couple, 1.0) / d_eff
                g_mat[i, i] += g_ij
                g_mat[j, j] += g_ij
                g_mat[i, j] -= g_ij
                g_mat[j, i] -= g_ij

        dt_board = np.linalg.solve(g_mat, p_vec)

        items: list[dict[str, Any]] = []
        max_junction_c = ambient_temp_c
        max_board_c = ambient_temp_c
        all_passed: bool | None = None
        has_limit = False

        for i, meta in enumerate(node_meta):
            dt_b = float(dt_board[i])
            board_t = ambient_temp_c + dt_b
            junction_t = board_t + meta["power_w"] * meta["theta_jb"]
            eff_rth = (junction_t - ambient_temp_c) / meta["power_w"] if meta["power_w"] > 1e-9 else None
            limit_c = meta["max_temp_c"]
            margin_c = (limit_c - junction_t) if limit_c is not None else None
            passed_i: bool | None = None
            if limit_c is not None:
                has_limit = True
                passed_i = junction_t <= limit_c + 1e-6
                all_passed = passed_i if all_passed is None else (all_passed and passed_i)

            max_board_c = max(max_board_c, board_t)
            max_junction_c = max(max_junction_c, junction_t)
            items.append({
                "comp_ref": meta["comp_ref"],
                "power_w": round(meta["power_w"], 4),
                "board_temp_c": round(board_t, 3),
                "junction_temp_c": round(junction_t, 3),
                "delta_t_c": round(junction_t - ambient_temp_c, 3),
                "effective_rth_c_per_w": round(eff_rth, 3) if eff_rth is not None else None,
                "thermal_via_count": meta["thermal_via_count"],
                "copper_spread_area_mm2": round(meta["pour_area_mm2"], 3),
                "max_temp_c": limit_c,
                "margin_c": round(margin_c, 3) if margin_c is not None else None,
                "passed": passed_i,
            })

        return PluginResult(
            plugin_name=self.name,
            plugin_version=self.version,
            domain=self.domain,
            evidence_level=self.evidence_level,
            passed=all_passed if has_limit else True,
            assumptions=assumptions,
            unknowns=unknowns,
            metrics={
                "node_count": n,
                "ambient_temp_c": ambient_temp_c,
                "total_power_w": round(float(np.sum(p_vec)), 4),
                "max_board_temp_c": round(max_board_c, 3),
                "max_junction_temp_c": round(max_junction_c, 3),
                "effective_k_in_plane_w_per_mk": round(k_eff * 1000.0, 3),
            },
            items=items,
        )
