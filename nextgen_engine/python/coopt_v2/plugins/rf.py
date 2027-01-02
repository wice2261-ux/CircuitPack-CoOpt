"""RF transmission-line, via-fence spacing, attenuation, and coupling plugin."""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

from shapely.geometry import LineString, Point

from ..protocol.board import BoardIRv2, TrackV2
from ..protocol.constraints import Contractv2
from .base import AnalysisPlugin, PluginEvidenceLevel, PluginResult, tracks_and_vias
from .impedance import ConfirmedStackupSpec, _calc_for_layer, _track_length_mm, extract_confirmed_stackup

C_MM_PER_GHZ = 299.792458          # Speed of light: mm * GHz
MU0_H_PER_M = 4.0 * math.pi * 1e-7
CU_RHO_OHM_M = 1.68e-8
NP_TO_DB = 8.685889638
_GROUND_RE = re.compile(r"(?:^|[_-])(?:gnd|agnd|dgnd|pgnd|vss|ground)(?:$|[_-]|[0-9])", re.IGNORECASE)


def _is_ground_name(name: str) -> bool:
    if not name:
        return False
    return bool(_GROUND_RE.search(name.strip()))


def guided_wavelength_mm(freq_ghz: float, er_eff: float) -> float:
    if freq_ghz <= 0 or er_eff <= 0:
        raise ValueError("freq_ghz and er_eff must be positive")
    return C_MM_PER_GHZ / (freq_ghz * math.sqrt(er_eff))


def conductor_attenuation_db_per_cm(freq_ghz: float, z0_ohm: float, width_mm: float, rho_ohm_m: float = CU_RHO_OHM_M) -> float:
    """Skin-depth conductor attenuation approximation (dB/cm)."""
    if freq_ghz <= 0 or z0_ohm <= 0 or width_mm <= 0:
        return 0.0
    freq_hz = freq_ghz * 1e9
    r_s = math.sqrt(math.pi * freq_hz * MU0_H_PER_M * rho_ohm_m)
    w_m = width_mm * 1e-3
    alpha_np_per_m = r_s / (z0_ohm * w_m)
    return NP_TO_DB * alpha_np_per_m * 0.01


def dielectric_attenuation_db_per_cm(freq_ghz: float, er: float, er_eff: float, loss_tangent: float) -> float:
    """Microstrip/stripline dielectric attenuation (dB/cm)."""
    if freq_ghz <= 0 or er <= 1.0 or er_eff <= 1.0 or loss_tangent <= 0:
        return 0.0
    freq_hz = freq_ghz * 1e9
    c_m_per_s = 299792458.0
    q_factor = (er * (er_eff - 1.0)) / (er_eff * (er - 1.0)) if er_eff < er else 1.0
    alpha_np_per_m = (math.pi * freq_hz * math.sqrt(er_eff) / c_m_per_s) * q_factor * loss_tangent
    return NP_TO_DB * alpha_np_per_m * 0.01


def _fence_spacings_along_tracks(net_tracks: list[TrackV2], gnd_vias: list[Any], corridor_mm: float) -> tuple[int, float | None, float | None]:
    """Compute ground via fence count and consecutive spacings along an RF net."""
    if not net_tracks or not gnd_vias:
        return 0, None, None
    seg_lines = [
        (LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)]), t)
        for t in net_tracks
        if _track_length_mm(t) > 1e-6
    ]
    if not seg_lines:
        return 0, None, None

    fence_pts: list[tuple[float, float]] = []
    seen_via_ids: set[str] = set()
    for v in gnd_vias:
        if v.id in seen_via_ids:
            continue
        pt = Point(v.x_mm, v.y_mm)
        if any(line.distance(pt) <= corridor_mm for line, _ in seg_lines):
            seen_via_ids.add(v.id)
            fence_pts.append((float(v.x_mm), float(v.y_mm)))

    count = len(fence_pts)
    if count < 2:
        return count, None, None

    # Order vias along the primary trace direction (PCA / longest-span axis) and compute neighbor distances.
    # For single-sided or dual-sided fences, nearest-neighbor spacing along each side reflects true gap;
    # here we compute sorted nearest-neighbor distance along the RF path, splitting left/right sides when present.
    main_line = max(seg_lines, key=lambda pair: pair[0].length)[0]
    (x0, y0), (x1, y1) = main_line.coords[0], main_line.coords[-1]
    ux, uy = x1 - x0, y1 - y0
    norm = math.hypot(ux, uy) or 1.0
    ux, uy = ux / norm, uy / norm

    left_proj: list[tuple[float, float, float]] = []
    right_proj: list[tuple[float, float, float]] = []
    for vx, vy in fence_pts:
        dx, dy = vx - x0, vy - y0
        along = dx * ux + dy * uy
        cross = dx * (-uy) + dy * ux
        if cross >= 0:
            left_proj.append((along, vx, vy))
        else:
            right_proj.append((along, vx, vy))

    spacings: list[float] = []
    for side in (left_proj, right_proj):
        if len(side) >= 2:
            side.sort(key=lambda item: item[0])
            for a, b in zip(side, side[1:]):
                spacings.append(math.hypot(b[1] - a[1], b[2] - a[2]))

    if not spacings:
        # One via on each side of the trace — spacing is their direct separation.
        all_sorted = sorted(left_proj + right_proj, key=lambda item: item[0])
        for a, b in zip(all_sorted, all_sorted[1:]):
            spacings.append(math.hypot(b[1] - a[1], b[2] - a[2]))

    return count, max(spacings), (sum(spacings) / len(spacings))


def _crosstalk_proxy(net_tracks: list[TrackV2], all_tracks: list[TrackV2], h_mm: float, lambda_g_mm: float) -> tuple[float, float, str | None]:
    """Compute backward crosstalk coupling proxy k_b = 1 / (1 + (s/h)^2) against parallel same-layer neighbors."""
    max_kb = 0.0
    max_coupled_len = 0.0
    worst_aggressor: str | None = None
    quarter_wave = max(lambda_g_mm * 0.25, 1e-3)

    for vt in net_tracks:
        v_len = _track_length_mm(vt)
        if v_len < 0.05:
            continue
        v_dx, v_dy = vt.end_x_mm - vt.start_x_mm, vt.end_y_mm - vt.start_y_mm
        v_ang = math.atan2(v_dy, v_dx)
        ux, uy = v_dx / v_len, v_dy / v_len
        for at in all_tracks:
            if at.layer_id != vt.layer_id or at.net == vt.net or not at.net:
                continue
            a_len = _track_length_mm(at)
            if a_len < 0.05:
                continue
            a_ang = math.atan2(at.end_y_mm - at.start_y_mm, at.end_x_mm - at.start_x_mm)
            da = abs((v_ang - a_ang) % math.pi)
            da = min(da, math.pi - da)
            if da > math.radians(15.0):
                continue
            # Project aggressor endpoints onto victim local axis to measure coupled overlap length.
            pa0 = (at.start_x_mm - vt.start_x_mm) * ux + (at.start_y_mm - vt.start_y_mm) * uy
            pa1 = (at.end_x_mm - vt.start_x_mm) * ux + (at.end_y_mm - vt.start_y_mm) * uy
            ov_lo = max(0.0, min(pa0, pa1))
            ov_hi = min(v_len, max(pa0, pa1))
            coupled_len = ov_hi - ov_lo
            if coupled_len <= 0.05:
                continue
            v_line = LineString([(vt.start_x_mm, vt.start_y_mm), (vt.end_x_mm, vt.end_y_mm)])
            a_line = LineString([(at.start_x_mm, at.start_y_mm), (at.end_x_mm, at.end_y_mm)])
            center_dist = v_line.distance(a_line)
            edge_gap = max(0.0, center_dist - 0.5 * (vt.width_mm + at.width_mm))
            kb_raw = 1.0 / (1.0 + (edge_gap / max(h_mm, 1e-3)) ** 2)
            kb_eff = kb_raw * min(1.0, coupled_len / quarter_wave)
            if kb_eff > max_kb:
                max_kb = kb_eff
                max_coupled_len = coupled_len
                worst_aggressor = at.net
    return max_kb, max_coupled_len, worst_aggressor


class RfPlugin(AnalysisPlugin):
    """RF transmission-line, via-fence spacing, loss, and coupling analyzer."""

    @property
    def name(self) -> str:
        return "rf"

    @property
    def domain(self) -> str:
        return "rf"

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
        freq_ghz = options.get("freq_ghz")
        confirmed_stackup: ConfirmedStackupSpec | dict[str, Any] | None = options.get("confirmed_stackup")
        target_z0_ohm = float(options.get("target_z0_ohm", 50.0))
        req_nets: list[str] | None = options.get("nets")
        comp_refs: list[str] | None = options.get("comp_refs")

        stackup, stackup_reasons = extract_confirmed_stackup(board, confirmed_stackup)
        unknowns: list[str] = []
        if freq_ghz is None or float(freq_ghz) <= 0:
            unknowns.append("missing_frequency_ghz")
        if stackup is None:
            unknowns.extend(stackup_reasons)

        tracks, vias = tracks_and_vias(board, routing)
        gnd_vias = [v for v in vias if _is_ground_name(v.net)]

        if unknowns:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=[
                    "RF electrical-length, loss, and via-fence lambda_g/10 checks require confirmed stackup and freq_ghz."
                ],
                unknowns=unknowns,
                metrics={"ground_via_count": len(gnd_vias), "stackup_confirmed": stackup is not None},
                items=[],
            )

        assert stackup is not None
        f_ghz = float(freq_ghz)
        tracks_by_net: dict[str, list[TrackV2]] = defaultdict(list)
        for tr in tracks:
            if tr.net:
                tracks_by_net[tr.net].append(tr)

        target_nets: list[str] = []
        if req_nets:
            target_nets = list(req_nets)
        elif comp_refs:
            ref_set = set(comp_refs)
            seen: set[str] = set()
            for comp in board.components:
                if comp.designator in ref_set or comp.id in ref_set:
                    for pad in comp.pads:
                        if pad.net and not _is_ground_name(pad.net) and pad.net not in seen:
                            seen.add(pad.net)
                            target_nets.append(pad.net)
        else:
            target_nets = [n for n in sorted(tracks_by_net) if not _is_ground_name(n)]

        assumptions = [
            f"RF analysis at {f_ghz:.4f} GHz against target Z0={target_z0_ohm:.1f} ohm.",
            "Conductor loss uses skin-depth surface resistance; dielectric loss uses q-factor tan(delta) formula.",
            "Crosstalk proxy k_b = 1/(1+(s/h)^2) scaled by min(1, L_coupled/(lambda_g/4)); full EM field requires EXTERNAL_SIMULATION.",
        ]

        items: list[dict[str, Any]] = []
        all_passed = True
        evaluated = 0

        for net_name in target_nets:
            net_tracks = tracks_by_net.get(net_name, [])
            if not net_tracks:
                unknowns.append(f"missing_routed_copper:{net_name}")
                all_passed = False
                continue

            len_by_layer: dict[int, float] = defaultdict(float)
            w_by_layer: dict[int, float] = defaultdict(float)
            total_len_mm = 0.0
            for tr in net_tracks:
                sl = _track_length_mm(tr)
                if sl > 0:
                    len_by_layer[tr.layer_id] += sl
                    w_by_layer[tr.layer_id] += sl * tr.width_mm
                    total_len_mm += sl
            if total_len_mm <= 0:
                continue

            dom_layer = max(len_by_layer, key=lambda lid: len_by_layer[lid])
            avg_w = w_by_layer[dom_layer] / len_by_layer[dom_layer]
            ls = stackup.for_layer(dom_layer)
            if ls is None:
                unknowns.append(f"missing_stackup_for_layer:{dom_layer}")
                all_passed = False
                continue

            z0, er_eff, _ = _calc_for_layer(ls, avg_w)
            lam_g = guided_wavelength_mm(f_ghz, er_eff)
            elec_deg = 360.0 * total_len_mm / lam_g
            is_quarter_wave = abs((elec_deg % 180.0) - 90.0) <= 15.0

            gamma = abs((z0 - target_z0_ohm) / (z0 + target_z0_ohm))
            return_loss_db = -20.0 * math.log10(max(gamma, 1e-12))
            vswr = (1.0 + gamma) / max(1.0 - gamma, 1e-9)

            # Attenuation (dB/cm and total insertion loss dB)
            alpha_c = conductor_attenuation_db_per_cm(f_ghz, z0, avg_w)
            alpha_d: float | None = None
            if ls.loss_tangent is not None:
                alpha_d = dielectric_attenuation_db_per_cm(f_ghz, ls.er, er_eff, ls.loss_tangent)
                total_alpha = alpha_c + alpha_d
            else:
                key = f"missing_loss_tangent:layer_{dom_layer}"
                if key not in unknowns:
                    unknowns.append(key)
                total_alpha = alpha_c
            insertion_loss_db = total_alpha * (total_len_mm / 10.0)

            # Shield / ground via fence spacing check
            corridor_mm = float(options.get("fence_corridor_mm", max(2.0, 4.0 * ls.dielectric_thickness_mm)))
            fence_count, max_spacing_mm, mean_spacing_mm = _fence_spacings_along_tracks(net_tracks, gnd_vias, corridor_mm)
            lam10 = lam_g / 10.0
            lam20 = lam_g / 20.0
            if fence_count < 2 or max_spacing_mm is None:
                fence_pass = False
                key = f"insufficient_shield_fence_vias:{net_name}"
                if key not in unknowns:
                    unknowns.append(key)
            else:
                fence_pass = max_spacing_mm <= lam10 + 1e-6

            max_kb, coupled_len_mm, worst_agg = _crosstalk_proxy(net_tracks, tracks, ls.dielectric_thickness_mm, lam_g)
            rl_pass = return_loss_db >= float(options.get("min_return_loss_db", 10.0))
            item_pass = fence_pass and rl_pass
            all_passed = all_passed and item_pass
            evaluated += 1

            items.append({
                "net": net_name,
                "layer_id": dom_layer,
                "topology": ls.topology,
                "total_length_mm": round(total_len_mm, 4),
                "avg_width_mm": round(avg_w, 5),
                "z0_ohm": round(z0, 3),
                "target_z0_ohm": target_z0_ohm,
                "reflection_coeff": round(gamma, 5),
                "return_loss_db": round(return_loss_db, 3),
                "vswr": round(vswr, 3),
                "er_eff": round(er_eff, 4),
                "lambda_g_mm": round(lam_g, 4),
                "electrical_length_deg": round(elec_deg, 3),
                "quarter_wave_stub_warning": is_quarter_wave,
                "fence_via_count": fence_count,
                "max_fence_spacing_mm": round(max_spacing_mm, 4) if max_spacing_mm is not None else None,
                "mean_fence_spacing_mm": round(mean_spacing_mm, 4) if mean_spacing_mm is not None else None,
                "lambda_g_over_10_mm": round(lam10, 4),
                "lambda_g_over_20_mm": round(lam20, 4),
                "fence_pass": fence_pass,
                "alpha_c_db_per_cm": round(alpha_c, 5),
                "alpha_d_db_per_cm": round(alpha_d, 5) if alpha_d is not None else None,
                "insertion_loss_db": round(insertion_loss_db, 4),
                "max_crosstalk_kb": round(max_kb, 5),
                "max_coupled_length_mm": round(coupled_len_mm, 4),
                "worst_aggressor_net": worst_agg,
                "return_loss_pass": rl_pass,
                "passed": item_pass,
            })

        if evaluated == 0:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=assumptions,
                unknowns=unknowns or ["no_routed_rf_nets_found"],
                metrics={"freq_ghz": f_ghz, "evaluated_count": 0},
                items=[],
            )

        return PluginResult(
            plugin_name=self.name,
            plugin_version=self.version,
            domain=self.domain,
            evidence_level=self.evidence_level,
            passed=all_passed,
            assumptions=assumptions,
            unknowns=unknowns,
            metrics={
                "freq_ghz": f_ghz,
                "target_z0_ohm": target_z0_ohm,
                "evaluated_count": evaluated,
                "passed_count": sum(1 for item in items if item.get("passed") is True),
                "failed_count": sum(1 for item in items if item.get("passed") is False),
            },
            items=items,
        )
