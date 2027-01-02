"""Confirmed-stackup controlled impedance and propagation delay plugin."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Literal

from pydantic import Field, model_validator

from ..protocol.base import ProtocolModel
from ..protocol.board import BoardIRv2, TrackV2
from ..protocol.constraints import Contractv2
from ..protocol.physics import ConfirmedLayerDielectric, ConfirmedStackupSpec
from .base import AnalysisPlugin, PluginEvidenceLevel, PluginResult, tracks_and_vias

C_MM_PER_PS = 0.299792458  # Speed of light in vacuum (mm/ps)
ETA0_OHM = 376.730313668   # Free-space wave impedance (ohms)


def extract_confirmed_stackup(
    board: BoardIRv2,
    confirmed_stackup: ConfirmedStackupSpec | dict[str, Any] | None = None,
) -> tuple[ConfirmedStackupSpec | None, list[str]]:
    """Return a confirmed stackup spec or specific reasons why stackup is unverified.

    Solder-mask entries are strictly ignored as substrate dielectric.
    """
    if confirmed_stackup is not None:
        if isinstance(confirmed_stackup, ConfirmedStackupSpec):
            return confirmed_stackup, []
        if isinstance(confirmed_stackup, dict):
            try:
                spec = ConfirmedStackupSpec.model_validate(confirmed_stackup)
                return spec, []
            except Exception as exc:
                return None, [f"invalid_confirmed_stackup:{exc}"]
        return None, ["invalid_confirmed_stackup_type"]

    raw_layers = list(board.layer_phys_raw or ())
    if not raw_layers:
        return None, ["stackup_missing:no_layer_phys_raw"]

    # Strictly keep only copper and dielectric substrate entries; ignore solder_mask, silkscreen, paste, other.
    dielectric_entries = [entry for entry in raw_layers if entry.layer_role == "dielectric"]
    copper_entries = [entry for entry in raw_layers if entry.layer_role == "copper"]

    if not dielectric_entries:
        has_mask = any(entry.layer_role == "solder_mask" for entry in raw_layers)
        if has_mask:
            return None, ["stackup_not_confirmed:only_solder_mask_present_no_dielectric_substrate"]
        return None, ["stackup_not_confirmed:no_dielectric_layers"]

    reasons: list[str] = []
    valid_dielectrics = []
    for entry in dielectric_entries:
        if entry.confidence != "confirmed":
            reasons.append(f"stackup_not_confirmed:layer_{entry.layer_id}_confidence_{entry.confidence}")
            continue
        if entry.thickness_mm is None or entry.thickness_mm <= 0:
            reasons.append(f"dielectric_thickness_missing_or_invalid:layer_{entry.layer_id}")
            continue
        if entry.permittivity_raw is None or entry.permittivity_raw <= 1.0:
            reasons.append(f"dielectric_permittivity_missing_or_invalid:layer_{entry.layer_id}")
            continue
        valid_dielectrics.append(entry)

    if reasons or not valid_dielectrics:
        if not reasons:
            reasons.append("stackup_not_confirmed:no_valid_confirmed_dielectric")
        return None, reasons

    if len(copper_entries) < 2:
        return None, ["stackup_not_confirmed:fewer_than_two_copper_layers"]

    # Order physical layers by z_index (fallback to list order if z_index absent).
    physical = [entry for entry in raw_layers if entry.layer_role in ("copper", "dielectric")]
    if all(entry.z_index is not None for entry in physical):
        physical.sort(key=lambda e: int(e.z_index or 0))

    cu_by_idx = [(idx, entry) for idx, entry in enumerate(physical) if entry.layer_role == "copper"]
    layer_specs: list[ConfirmedLayerDielectric] = []
    board_thickness = 0.0
    for entry in physical:
        if entry.thickness_mm is not None and entry.thickness_mm > 0:
            board_thickness += float(entry.thickness_mm)

    def _find_adjacent_ref(pos_idx: int, direction: int):
        diel_list = []
        j = pos_idx + direction
        while 0 <= j < len(physical):
            cand = physical[j]
            if cand.layer_role == "dielectric":
                diel_list.append(cand)
            elif cand.layer_role == "copper":
                if diel_list:
                    return cand, diel_list
                return None, []
            j += direction
        return None, []

    for pos_idx, cu in cu_by_idx:
        t_cu = float(cu.thickness_mm) if (cu.thickness_mm is not None and cu.thickness_mm > 0) else 0.035
        ref_lo, diel_lo = _find_adjacent_ref(pos_idx, -1)
        ref_hi, diel_hi = _find_adjacent_ref(pos_idx, +1)

        if ref_lo is not None and ref_hi is not None and diel_lo and diel_hi:
            h_lo = sum(float(d.thickness_mm or 0.0) for d in diel_lo)
            h_hi = sum(float(d.thickness_mm or 0.0) for d in diel_hi)
            b_mm = h_lo + h_hi + t_cu
            all_d = diel_lo + diel_hi
            er_eff_sub = sum(float(d.permittivity_raw or 0.0) * float(d.thickness_mm or 0.0) for d in all_d) / (h_lo + h_hi)
            loss_vals = [float(d.loss_tangent_raw) for d in all_d if d.loss_tangent_raw is not None and d.loss_tangent_raw >= 0]
            loss_t = (sum(loss_vals) / len(loss_vals)) if len(loss_vals) == len(all_d) else None
            layer_specs.append(ConfirmedLayerDielectric(
                layer_id=cu.layer_id,
                reference_layer_id=ref_lo.layer_id,
                topology="stripline",
                dielectric_thickness_mm=b_mm,
                dielectric_thickness_upper_mm=h_hi,
                copper_thickness_mm=t_cu,
                er=er_eff_sub,
                loss_tangent=loss_t,
            ))
        elif ref_lo is not None and diel_lo:
            h_mm = sum(float(d.thickness_mm or 0.0) for d in diel_lo)
            er_avg = sum(float(d.permittivity_raw or 0.0) * float(d.thickness_mm or 0.0) for d in diel_lo) / h_mm
            loss_vals = [float(d.loss_tangent_raw) for d in diel_lo if d.loss_tangent_raw is not None and d.loss_tangent_raw >= 0]
            loss_t = (sum(loss_vals) / len(loss_vals)) if len(loss_vals) == len(diel_lo) else None
            layer_specs.append(ConfirmedLayerDielectric(
                layer_id=cu.layer_id,
                reference_layer_id=ref_lo.layer_id,
                topology="microstrip",
                dielectric_thickness_mm=h_mm,
                copper_thickness_mm=t_cu,
                er=er_avg,
                loss_tangent=loss_t,
            ))
        elif ref_hi is not None and diel_hi:
            h_mm = sum(float(d.thickness_mm or 0.0) for d in diel_hi)
            er_avg = sum(float(d.permittivity_raw or 0.0) * float(d.thickness_mm or 0.0) for d in diel_hi) / h_mm
            loss_vals = [float(d.loss_tangent_raw) for d in diel_hi if d.loss_tangent_raw is not None and d.loss_tangent_raw >= 0]
            loss_t = (sum(loss_vals) / len(loss_vals)) if len(loss_vals) == len(diel_hi) else None
            layer_specs.append(ConfirmedLayerDielectric(
                layer_id=cu.layer_id,
                reference_layer_id=ref_hi.layer_id,
                topology="microstrip",
                dielectric_thickness_mm=h_mm,
                copper_thickness_mm=t_cu,
                er=er_avg,
                loss_tangent=loss_t,
            ))

    if not layer_specs:
        return None, ["stackup_not_confirmed:no_copper_dielectric_adjacency"]

    spec = ConfirmedStackupSpec(
        stackup_name="derived_from_confirmed_layer_phys",
        board_thickness_mm=board_thickness if board_thickness > 0 else 1.6,
        layers=layer_specs,
        source="board.layer_phys_raw",
        confidence="confirmed",
    )
    return spec, []


def microstrip_z0(w_mm: float, h_mm: float, t_mm: float, er: float) -> tuple[float, float, float]:
    """Hammerstad-Jensen microstrip characteristic impedance, effective Er, and delay.

    Returns ``(z0_ohm, er_eff, tpd_ps_per_mm)``.
    """
    if w_mm <= 0 or h_mm <= 0 or t_mm < 0 or er <= 1.0:
        raise ValueError("microstrip_z0 requires w_mm>0, h_mm>0, t_mm>=0, er>1.0")
    u = w_mm / h_mm
    if t_mm > 0:
        th = t_mm / h_mm
        coth = 1.0 / math.tanh(math.sqrt(6.517 * u))
        du1 = (th / math.pi) * math.log(1.0 + (4.0 * math.e) / (th * coth * coth))
        cosh_arg = min(math.sqrt(er - 1.0), 50.0)
        dur = 0.5 * (1.0 + 1.0 / math.cosh(cosh_arg)) * du1
    else:
        du1 = 0.0
        dur = 0.0

    u1 = u + du1
    ur = u + dur
    a_u = (
        1.0
        + (1.0 / 49.0) * math.log((u1**4 + (u1 / 52.0) ** 2) / (u1**4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u1 / 18.1) ** 3)
    )
    b_er = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u1) ** (-a_u * b_er)

    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / ur) ** 0.7528))
    z01 = (ETA0_OHM / (2.0 * math.pi)) * math.log(f_u / ur + math.sqrt(1.0 + (2.0 / ur) ** 2))
    z0 = z01 / math.sqrt(er_eff)
    tpd_ps_per_mm = math.sqrt(er_eff) / C_MM_PER_PS
    return z0, er_eff, tpd_ps_per_mm


def stripline_z0(w_mm: float, b_mm: float, t_mm: float, er: float) -> tuple[float, float, float]:
    """Wadell (Eq. 4.3.2.1) / IPC-2141 centered stripline impedance and delay.

    ``b_mm`` is the total plane-to-plane dielectric spacing.
    Returns ``(z0_ohm, er_eff, tpd_ps_per_mm)`` with ``er_eff == er``.
    """
    if w_mm <= 0 or b_mm <= 0 or t_mm < 0 or t_mm >= b_mm or er <= 1.0:
        raise ValueError("stripline_z0 requires w_mm>0, b_mm>0, 0<=t_mm<b_mm, er>1.0")
    bt = b_mm - t_mm
    if t_mm > 0:
        m = 6.0 / (3.0 + 2.0 * t_mm / bt)
        dw = (t_mm / math.pi) * (
            1.0
            - 0.5
            * math.log(
                (t_mm / (2.0 * b_mm - t_mm)) ** 2
                + (t_mm / (4.0 * math.pi * (w_mm + 1.1 * t_mm))) ** m
            )
        )
        w_eff = max(w_mm, w_mm + dw)
    else:
        w_eff = w_mm

    u = 4.0 * bt / (math.pi * w_eff)
    z0 = (ETA0_OHM / (4.0 * math.pi * math.sqrt(er))) * math.log(
        1.0 + u * (2.0 * u + math.sqrt((2.0 * u) ** 2 + 6.27))
    )
    er_eff = float(er)
    tpd_ps_per_mm = math.sqrt(er_eff) / C_MM_PER_PS
    return z0, er_eff, tpd_ps_per_mm


def diff_impedance(
    z0_ohm: float,
    gap_mm: float,
    h_mm: float,
    topology: Literal["microstrip", "stripline"] = "microstrip",
) -> float:
    """IPC-2141 edge-coupled differential impedance from single-ended Z0."""
    if z0_ohm <= 0 or gap_mm < 0 or h_mm <= 0:
        raise ValueError("diff_impedance requires z0_ohm>0, gap_mm>=0, h_mm>0")
    if topology == "stripline":
        k, c = 0.347, 2.9
    else:
        k, c = 0.48, 0.96
    return 2.0 * z0_ohm * (1.0 - k * math.exp(-c * gap_mm / h_mm))


def solve_width_for_impedance(
    target_ohm: float,
    h_mm: float,
    t_mm: float,
    er: float,
    *,
    topology: Literal["microstrip", "stripline"] = "microstrip",
    differential: bool = False,
    gap_mm: float = 0.15,
    w_min_mm: float = 0.05,
    w_max_mm: float = 5.0,
) -> float | None:
    """Deterministic bisection solving for trace width achieving target impedance within 0.05 ohm."""
    if target_ohm <= 0 or h_mm <= 0 or er <= 1.0 or w_min_mm <= 0 or w_max_mm <= w_min_mm:
        return None
    fn = stripline_z0 if topology == "stripline" else microstrip_z0

    def _eval(w: float) -> float:
        z0, _, _ = fn(w, h_mm, t_mm, er)
        if differential:
            return diff_impedance(z0, gap_mm, h_mm, topology=topology)
        return z0

    z_hi = _eval(w_min_mm)  # narrow trace -> highest Z
    z_lo = _eval(w_max_mm)  # wide trace -> lowest Z
    if target_ohm > z_hi + 0.05 or target_ohm < z_lo - 0.05:
        return None

    lo, hi = w_min_mm, w_max_mm
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        z_mid = _eval(mid)
        if abs(z_mid - target_ohm) <= 0.01:
            return round(mid, 5)
        if z_mid > target_ohm:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return round(mid, 5) if abs(_eval(mid) - target_ohm) <= 0.05 else None


def _track_length_mm(track: TrackV2) -> float:
    dx = track.end_x_mm - track.start_x_mm
    dy = track.end_y_mm - track.start_y_mm
    chord = math.hypot(dx, dy)
    if track.arc_angle_deg and abs(track.arc_angle_deg) > 1e-6 and chord > 0:
        theta = math.radians(abs(track.arc_angle_deg))
        return chord * (theta / 2.0) / math.sin(theta / 2.0)
    return chord


def _estimate_pair_gap_mm(pos_tracks: list[TrackV2], neg_tracks: list[TrackV2]) -> float | None:
    """Estimate edge-to-edge gap between closest parallel same-layer positive/negative segments."""
    from shapely.geometry import LineString

    gaps: list[tuple[float, float]] = []
    for pt in pos_tracks:
        p_len = _track_length_mm(pt)
        if p_len < 0.05:
            continue
        p_ang = math.atan2(pt.end_y_mm - pt.start_y_mm, pt.end_x_mm - pt.start_x_mm)
        p_line = LineString([(pt.start_x_mm, pt.start_y_mm), (pt.end_x_mm, pt.end_y_mm)])
        for nt in neg_tracks:
            if nt.layer_id != pt.layer_id:
                continue
            n_len = _track_length_mm(nt)
            if n_len < 0.05:
                continue
            n_ang = math.atan2(nt.end_y_mm - nt.start_y_mm, nt.end_x_mm - nt.start_x_mm)
            da = abs((p_ang - n_ang) % math.pi)
            da = min(da, math.pi - da)
            if da > math.radians(15.0):
                continue
            center_dist = p_line.distance(LineString([(nt.start_x_mm, nt.start_y_mm), (nt.end_x_mm, nt.end_y_mm)]))
            edge_gap = center_dist - 0.5 * (pt.width_mm + nt.width_mm)
            if 0.0 <= edge_gap <= 5.0:
                gaps.append((edge_gap, min(p_len, n_len)))
    if not gaps:
        return None
    total_w = sum(w for _, w in gaps)
    return sum(g * w for g, w in gaps) / total_w if total_w > 0 else None


def _calc_for_layer(layer_spec: ConfirmedLayerDielectric, width_mm: float) -> tuple[float, float, float]:
    if layer_spec.topology == "stripline":
        return stripline_z0(width_mm, layer_spec.dielectric_thickness_mm, layer_spec.copper_thickness_mm, layer_spec.er)
    return microstrip_z0(width_mm, layer_spec.dielectric_thickness_mm, layer_spec.copper_thickness_mm, layer_spec.er)


def _summarize_net_tracks(
    net_tracks: list[TrackV2],
    stackup: ConfirmedStackupSpec,
    unknowns: list[str],
    label: str,
) -> dict[str, Any] | None:
    if not net_tracks:
        return None
    len_by_layer: dict[int, float] = defaultdict(float)
    weighted_w_by_layer: dict[int, float] = defaultdict(float)
    total_delay_ps = 0.0
    total_len_mm = 0.0
    delay_complete = True

    for tr in net_tracks:
        seg_len = _track_length_mm(tr)
        if seg_len <= 0:
            continue
        len_by_layer[tr.layer_id] += seg_len
        weighted_w_by_layer[tr.layer_id] += seg_len * tr.width_mm
        total_len_mm += seg_len
        ls = stackup.for_layer(tr.layer_id)
        if ls is not None:
            _, _, tpd = _calc_for_layer(ls, tr.width_mm)
            total_delay_ps += seg_len * tpd
        else:
            delay_complete = False
            key = f"missing_stackup_for_layer:{tr.layer_id}"
            if key not in unknowns:
                unknowns.append(key)

    if total_len_mm <= 0:
        return None
    dom_layer = max(len_by_layer, key=lambda lid: len_by_layer[lid])
    dom_len = len_by_layer[dom_layer]
    avg_width = weighted_w_by_layer[dom_layer] / dom_len
    ls = stackup.for_layer(dom_layer)
    if ls is None:
        unknowns.append(f"unmodeled_dominant_layer:{label}:layer_{dom_layer}")
        return None
    z0, er_eff, tpd = _calc_for_layer(ls, avg_width)
    return {
        "dominant_layer_id": dom_layer,
        "topology": ls.topology,
        "avg_width_mm": avg_width,
        "total_length_mm": total_len_mm,
        "z0_ohm": z0,
        "er_eff": er_eff,
        "tpd_ps_per_mm": tpd,
        "total_delay_ps": total_delay_ps if delay_complete else None,
        "layer_spec": ls,
    }


class ImpedancePlugin(AnalysisPlugin):
    """Controlled impedance & propagation delay analyzer gated on confirmed stackup."""

    @property
    def name(self) -> str:
        return "impedance"

    @property
    def domain(self) -> str:
        return "impedance"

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
        confirmed_stackup = options.get("confirmed_stackup")
        stackup, missing_reasons = extract_confirmed_stackup(board, confirmed_stackup)
        if stackup is None:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=["Refused to fabricate controlled impedance without a confirmed dielectric stackup."],
                unknowns=missing_reasons,
                metrics={"stackup_confirmed": False},
                items=[],
            )

        tracks, _ = tracks_and_vias(board, routing)
        tracks_by_net: dict[str, list[TrackV2]] = defaultdict(list)
        for tr in tracks:
            if tr.net:
                tracks_by_net[tr.net].append(tr)

        targets: list[dict[str, Any]] | None = options.get("targets")
        nets: list[str] | None = options.get("nets")
        default_z0 = float(options.get("default_target_z0_ohm", 50.0))
        default_zdiff = float(options.get("default_diff_target_ohm", 90.0))
        default_tol_pct = float(options.get("tolerance_pct", 10.0))
        default_max_skew_ps = options.get("max_skew_ps")

        assumptions = [
            "Microstrip uses Hammerstad-Jensen model; stripline uses Wadell (Eq. 4.3.2.1) / IPC-2141 model.",
            "Differential coupling uses IPC-2141 edge-coupled exponential approximation.",
            f"Stackup source: {stackup.source} (name={stackup.stackup_name or 'unnamed'}).",
        ]
        unknowns: list[str] = []
        items: list[dict[str, Any]] = []

        eval_specs: list[dict[str, Any]] = []
        if targets:
            for tgt in targets:
                eval_specs.append(tgt if isinstance(tgt, dict) else tgt.model_dump())
        else:
            if contract is not None:
                for pair in contract.diff_pairs:
                    if nets is not None and pair.positive_net not in nets and pair.negative_net not in nets:
                        continue
                    eval_specs.append({
                        "name": pair.name,
                        "mode": "differential",
                        "positive_net": pair.positive_net,
                        "negative_net": pair.negative_net,
                        "target_ohm": default_zdiff,
                        "tolerance_pct": default_tol_pct,
                        "gap_mm": pair.gap_mm,
                        "width_mm": pair.width_mm,
                        "max_skew_ps": default_max_skew_ps,
                    })
            if nets is not None:
                covered = {s.get("positive_net") for s in eval_specs} | {s.get("negative_net") for s in eval_specs}
                for net_name in nets:
                    if net_name not in covered:
                        eval_specs.append({
                            "name": net_name,
                            "mode": "single_ended",
                            "net": net_name,
                            "target_ohm": default_z0,
                            "tolerance_pct": default_tol_pct,
                        })
            elif not eval_specs:
                for net_name in sorted(tracks_by_net):
                    eval_specs.append({
                        "name": net_name,
                        "mode": "single_ended",
                        "net": net_name,
                        "target_ohm": default_z0,
                        "tolerance_pct": default_tol_pct,
                    })

        all_passed = True
        evaluated_count = 0

        for spec in eval_specs:
            mode = spec.get("mode", "single_ended")
            target_ohm = float(spec.get("target_ohm", default_zdiff if mode == "differential" else default_z0))
            tol_pct = float(spec.get("tolerance_pct", default_tol_pct))
            tol_ohm = target_ohm * (tol_pct / 100.0)
            label = str(spec.get("name") or spec.get("net") or spec.get("positive_net") or "target")

            if mode == "differential":
                p_net = str(spec.get("positive_net", ""))
                n_net = str(spec.get("negative_net", ""))
                p_tracks = tracks_by_net.get(p_net, [])
                n_tracks = tracks_by_net.get(n_net, [])
                p_sum = _summarize_net_tracks(p_tracks, stackup, unknowns, p_net)
                n_sum = _summarize_net_tracks(n_tracks, stackup, unknowns, n_net)
                if p_sum is None or n_sum is None:
                    unknowns.append(f"missing_routed_copper:{label}")
                    items.append({
                        "name": label,
                        "mode": "differential",
                        "positive_net": p_net,
                        "negative_net": n_net,
                        "target_ohm": target_ohm,
                        "passed": None,
                    })
                    all_passed = False
                    continue

                ls = p_sum["layer_spec"]
                avg_w = 0.5 * (p_sum["avg_width_mm"] + n_sum["avg_width_mm"])
                gap_est = _estimate_pair_gap_mm(p_tracks, n_tracks)
                gap_source = "routed_geometry"
                if gap_est is None:
                    gap_val = spec.get("gap_mm")
                    if gap_val is not None:
                        gap_est = float(gap_val)
                        gap_source = "contract_fallback"
                        assumptions.append(f"Pair {label!r} gap fell back to spec value {gap_est:.4f} mm.")
                    else:
                        unknowns.append(f"missing_diff_pair_gap:{label}")
                        all_passed = False
                        continue

                z0_avg, er_eff, tpd = _calc_for_layer(ls, avg_w)
                z_diff = diff_impedance(z0_avg, gap_est, ls.dielectric_thickness_mm, topology=ls.topology)
                rec_w = solve_width_for_impedance(
                    target_ohm,
                    ls.dielectric_thickness_mm,
                    ls.copper_thickness_mm,
                    ls.er,
                    topology=ls.topology,
                    differential=True,
                    gap_mm=gap_est,
                )
                skew_ps = (
                    abs(p_sum["total_delay_ps"] - n_sum["total_delay_ps"])
                    if p_sum["total_delay_ps"] is not None and n_sum["total_delay_ps"] is not None
                    else None
                )
                max_skew = spec.get("max_skew_ps", default_max_skew_ps)
                z_ok = abs(z_diff - target_ohm) <= tol_ohm
                skew_ok = (skew_ps <= float(max_skew)) if (max_skew is not None and skew_ps is not None) else True
                passed = z_ok and skew_ok
                evaluated_count += 1
                all_passed = all_passed and passed
                items.append({
                    "name": label,
                    "mode": "differential",
                    "positive_net": p_net,
                    "negative_net": n_net,
                    "layer_id": ls.layer_id,
                    "topology": ls.topology,
                    "avg_width_mm": round(avg_w, 5),
                    "gap_mm": round(gap_est, 5),
                    "gap_source": gap_source,
                    "z0_ohm": round(z0_avg, 3),
                    "z_diff_ohm": round(z_diff, 3),
                    "target_ohm": round(target_ohm, 3),
                    "tolerance_pct": tol_pct,
                    "er_eff": round(er_eff, 4),
                    "tpd_ps_per_mm": round(tpd, 4),
                    "total_delay_pos_ps": round(p_sum["total_delay_ps"], 3) if p_sum["total_delay_ps"] is not None else None,
                    "total_delay_neg_ps": round(n_sum["total_delay_ps"], 3) if n_sum["total_delay_ps"] is not None else None,
                    "delay_skew_ps": round(skew_ps, 3) if skew_ps is not None else None,
                    "recommended_width_mm": rec_w,
                    "passed": passed,
                })
            else:
                net_name = str(spec.get("net") or label)
                n_tracks = tracks_by_net.get(net_name, [])
                summary = _summarize_net_tracks(n_tracks, stackup, unknowns, net_name)
                if summary is None:
                    unknowns.append(f"missing_routed_copper:{net_name}")
                    items.append({
                        "name": label,
                        "mode": "single_ended",
                        "net": net_name,
                        "target_ohm": target_ohm,
                        "passed": None,
                    })
                    all_passed = False
                    continue

                ls = summary["layer_spec"]
                rec_w = solve_width_for_impedance(
                    target_ohm,
                    ls.dielectric_thickness_mm,
                    ls.copper_thickness_mm,
                    ls.er,
                    topology=ls.topology,
                    differential=False,
                )
                passed = abs(summary["z0_ohm"] - target_ohm) <= tol_ohm
                evaluated_count += 1
                all_passed = all_passed and passed
                items.append({
                    "name": label,
                    "mode": "single_ended",
                    "net": net_name,
                    "layer_id": ls.layer_id,
                    "topology": ls.topology,
                    "avg_width_mm": round(summary["avg_width_mm"], 5),
                    "total_length_mm": round(summary["total_length_mm"], 4),
                    "z0_ohm": round(summary["z0_ohm"], 3),
                    "target_ohm": round(target_ohm, 3),
                    "tolerance_pct": tol_pct,
                    "er_eff": round(summary["er_eff"], 4),
                    "tpd_ps_per_mm": round(summary["tpd_ps_per_mm"], 4),
                    "total_delay_ps": round(summary["total_delay_ps"], 3) if summary["total_delay_ps"] is not None else None,
                    "recommended_width_mm": rec_w,
                    "passed": passed,
                })

        if evaluated_count == 0:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=assumptions,
                unknowns=unknowns or ["no_routed_impedance_targets_found"],
                metrics={"stackup_confirmed": True, "evaluated_count": 0},
                items=items,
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
                "stackup_confirmed": True,
                "board_thickness_mm": stackup.board_thickness_mm,
                "evaluated_count": evaluated_count,
                "passed_count": sum(1 for item in items if item.get("passed") is True),
                "failed_count": sum(1 for item in items if item.get("passed") is False),
            },
            items=items,
        )
