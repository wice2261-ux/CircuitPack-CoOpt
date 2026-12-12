# CoOpt-v2 Engine Protocol & Architecture Specification (`PROTOCOL_V2`)

> **Positioning**: Independent next-generation placement–routing co-optimization engine for JLCEDA Pro (`.eprj3` / `.epcb2`), developed in an isolated worktree (`feat/coopt-v2`, `nextgen_engine/`) without being constrained by the trunk M2/M3 MVP shortcuts. The main `cpco` repository can migrate cleanly to this protocol via the contract deltas documented at the end of this spec.

---

## 1. Core Design Philosophy

`CoOpt-v2` fuses cross-disciplinary mechanisms into a **compiler-style, dual-core co-optimization pipeline**:

- **Python Brain (`pydantic` + `shapely` + `numpy` + `ortools` CP-SAT)**: Protocol v2 extraction, exact polygon geometry, Pass 0 urban floorplanning, Pass 1 block-portal channel graph & port-inversion diagnostics + graph-coloring layer hints, Pass 2 routing-halo + `OR-Tools CP-SAT` discrete joint placement + TeX box-glue alignment, Pass 4 traffic-economics congestion pricing ($\lambda_e$) + Coase relocation quoting + counterfactual local trial/rollback + Benders feasibility cuts + two-tier low-token Agent advisor.
- **Rust Geometry & Routing Muscle (`coopt-router-rs` + Python reference fallback)**: `rstar` 2D R-Tree exact copper clearance index, pad escape check, decoupling direct routing, robotic 6D state-space coupled differential-pair sweep, shared-bus Steiner tree & 4-layer inner-plane via fanout, 45° octilinear PathFinder congestion routing, rubber-band/45° smoothing, and verifiable conflict witness emission.

---

## 2. Protocol v2 Data Models (`coopt_v2.protocol`)

All internal geometry and dimensions use **millimeters (`mm`)** and **degrees (`deg`)**. Conversion to/from JLCEDA `.epcb2` `mil` and `TRuleContext` `10 mil` units happens strictly at the `coopt_v2.adapters` boundary.

### 2.1 `BoardIRv2` & Exact Polygon Regions
Extends board representation with explicit polygon boundaries while keeping fast `bbox` indexes:

```text
GeometryRegion:
  region_id: str                 # Stable ID across iterations
  kind: "board_outline" | "cutout" | "keepout" | "copper_zone" | "route_keepin"
  layer_ids: list[int]           # [] or [12] = all layers; explicit copper IDs otherwise
  prohibit_types: list[str]      # e.g. ["COMPONENT", "TRACK", "VIA", "COPPER"]
  outer_ring_mm: list[tuple[float, float]]   # Closed CCW ring, rounded corners/arcs discretized
  holes_mm: list[list[tuple[float, float]]]  # Optional interior cutouts
  bbox: BBox2D                   # Axis-aligned index
  exact: bool                    # True if polyline/rect/circle exact; False if approximated
  approximation_tol_mm: float    # Max chord error (default 0.02 mm)
```

`ComponentV2` carries:
- `courtyard_polygon_mm: list[tuple[float, float]]` + `courtyard_bbox: BBox2D`
- `courtyard_source: "footprint" | "pad_envelope"` (never `None`—missing layer-48 courtyards deterministically synthesize a padded pad-envelope polygon).
- Each `PadV2` carries `pad_number`, `pad_id`, `net`, `rel_x_mm`, `rel_y_mm`, `width_mm`, `height_mm`, `layer_id`, `shape`, `is_through_hole: bool`, `hole_mm: float`.

`BoardIRv2` also records:
- `active_copper_layers: list[int]` (e.g. `[1, 2]` for 2L, `[1, 15, 16, 2]` for 4L)
- `plane_layer_nets: dict[int, str]` (e.g. `{15: "GND", 16: "3V3"}` when inferred or configured on 4L boards)
- `default_clearance_mm: float = 0.15`, `default_track_width_mm: float = 0.2`, `default_via_drill_mm: float = 0.3`, `default_via_diameter_mm: float = 0.6`.

### 2.2 `Contractv2` & Typed Endpoint Identity
- **Immutable Hard Invariant**: `preserve_schematic_pins: bool = True` (verified independently before and after every writeback).
- **Typed Endpoint Reference (`TypedEndpointRef`)**:
  ```text
  TypedEndpointRef:
    comp_id: str          # Stable PCB component ID
    designator: str       # Human-readable ref (e.g. "D1")
    pad_number: str       # Exact pad number (e.g. "1")
    pad_id: str = ""
    net: str              # Exact net name (e.g. "USB_DP")
    role: "diff_pos_in" | "diff_pos_out" | "diff_neg_in" | "diff_neg_out"
        | "decoupling_cap_pwr" | "decoupling_cap_gnd"
        | "ic_power_pin" | "ic_gnd_pin" | "bus_master" | "bus_slave" | "generic"
  ```
  - Backwards-compatible resolution: when loading legacy `flow_chain: list[str]` or empty `target_pin`, the resolver deterministically maps unique matches into `endpoint_refs` and emits explicit ambiguity records (`ambiguities: list[str]`) whenever a multi-channel ESD or multi-pin power IC has >1 candidate pad.
- **Pass 0 Urban Floorplanning Hints (`ZoneHint`)**:
  - `hint_id`, `targets` (`pack_id` or `designator`), `preferred_zone` (`NORTH|SOUTH|EAST|WEST|CENTER|EDGE_*`), `zone_bbox`, `repel_from`, `min_separation_mm`, `flow_axis`, `rationale`.
- **Pass 4 Level-2 Equity Waivers (`EquityWaiver`)**:
  - `waiver_id`, `case_signature`, `target_refs`, `waived_rule` (`top_only_allow_bottom | rigid_to_elastic | relax_decoupling_mm | allow_extra_diff_via | layer_preference_override`), `parameters`, `rationale`, `issued_by`, `verified`.
- **Jurisprudence Lexicographic Evaluation Tiers**:
  - **Tier 0 (Constitution — non-negotiable)**: schematic pin-net invariance, zero courtyard overlap, inside board outline & outside cutouts, keepout compliance, fixed component & locked copper invariance, real copper-to-copper / pad / via clearance DRC = 0.
  - **Tier 1 (Statute — strong constraints, waiver-auditable)**: 100% endpoint-level connectivity, `layer_policy`, `diff_pair` chain order & `max_vias`, `decoupling` distance limits (reporting geometric distance & routed length separately), `rigid` template fidelity (and 2-round same-witness `±2 mm` edge unlock), `board_edge` locks.
  - **Tier 2 (Custom — soft quality)**: total copper length, via count, channel congestion slack, TeX optical alignment score, template displacement.

### 2.3 `Feedbackv2` & Verifiable Conflict Witnesses
```text
ConflictWitness:
  witness_id: str
  signature: str          # Canonical hash(kind, sorted(object_refs), sorted(layer_ids), region_bucket)
  kind: "channel_overflow" | "pad_escape_blocked" | "diff_pair_sweep_blocked"
      | "diff_pair_polarity_cross" | "decoupling_detour" | "keepout_clearance"
      | "copper_clearance" | "unconnected_endpoint" | "solver_timeout"
  evidence_level: "HEURISTIC_CONGESTION" | "OBSERVED_GEOM_VIOLATION" | "CAPACITY_CUT_PROOF"
  object_refs: list[str]  # Stable comp_ids / net names / pack_ids
  layer_ids: list[int]
  region_bbox: BBox2D
  demand_mm: float
  capacity_mm: float
  overflow_mm: float
  pose_digest: str        # Digest of involved component poses when observed
  assumptions: list[str]  # Preconditions required for a CAPACITY_CUT_PROOF
  blocking_comp_ids: list[str]
  suggested_actions: list[str]
```
- Only `CAPACITY_CUT_PROOF` witnesses may generate permanent Benders hard exclusion cuts (`BendersCut`) in CP-SAT; `HEURISTIC_CONGESTION` or `solver_timeout` only lowers search priority or triggers local counterfactual trials.
- Two consecutive iterations emitting the same `witness.signature` involving a `rigid` `module_group` unlocks eligible non-core edge passives within `±edge_fallback_tolerance_mm` (default `2.0 mm`) relative to the original template.
- `Feedbackv2` also carries `channel_loads: list[ChannelEdgeLoad]`, `relocation_quotes: list[RelocationQuote]`, `connected_endpoints: int`, `total_endpoints: int`, `unconnected_endpoints: list[str]`, and dual decoupling stats (`geom_dist_mm` vs `routed_len_mm`).

### 2.4 `SPIv2` Capability Negotiation (`describe()`)
Both Python engines and subprocess/Rust engines expose `describe() -> EngineCapabilities`:
- `engine_name`, `engine_version`, `protocol_version="2.0"`, `role`
- Feature flags: `supports_polygon_regions`, `supports_typed_endpoints`, `supports_rigid_rotation`, `supports_benders_cuts`, `supports_coupled_diff_pair`, `supports_4layer_plane_fanout`, `supports_local_window`, `supports_witness_levels: list[str]`.
- The orchestrator validates required board/contract capabilities against `describe()` BEFORE running so hard constraints can never be silently ignored by an older plugin.

---

## 3. Independent Geometry DRC & Endpoint Connectivity Auditor (`coopt_v2.eval`)

Engine-independent verification using `Shapely` (`STRtree`):
1. **Pin-Net Invariance**: verifies exact `(designator, pad_number) -> net` identity against input board.
2. **Placement Geometry**: exact polygon containment inside `board_outline`, zero intersection with `cutout` / `COMPONENT` keepouts, zero same-side courtyard overlap, `fixed` pose invariance, `layer_policy` check, `rigid` template drift check.
3. **Copper Geometry DRC**:
   - Every track segment expanded by `width_mm / 2` and every via by `diameter_mm / 2` checked against `board_outline`, `cutout`, `TRACK`/`VIA`/`COPPER` keepouts, and all different-net pads/tracks/vias with clearance threshold (`net_class.clearance_mm` or board default).
4. **Endpoint-Level Copper Connectivity**:
   - Builds per-net physical connectivity graph (pads + tracks on same copper layer + vias connecting copper layers).
   - Reports exact connected/unconnected endpoints (catching e.g. a shared SPI net missing 1 of 4 IMU chips!).
5. **Dual Decoupling Report**:
   - Reports both `pad_geom_dist_mm` and `routed_path_len_mm` per decoupling pair, without silently collapsing them.

---

## 4. Planned Trunk Migration Delta (Summary)

When `CoOpt-v2` is validated across `BoardA/B/C`, the main `cpco` repository only needs 4 backwards-compatible protocol upgrades:
1. Add `geometry_regions[]` + `courtyard_polygon_mm` + `active_copper_layers` to `cpco.ir.BoardIR`;
2. Add `endpoint_refs` + `zone_hints` + `equity_waivers` to `cpco.ir.ConstraintContract`;
3. Add `witnesses[]` + `channel_loads` + `relocation_quotes` + endpoint-level stats to `cpco.spi.RoutingFeedback` and `previous_placement`/`benders_cuts` to `PlacementRequest`;
4. Add `describe()` capability negotiation to `PlacementEngine` / `RoutingEngine` SPI and wire `coopt-router-rs` + `CoOpt-v2` via existing Python & JSON CLI plugin hooks.

## 5. Phase 2 Vertical Slice

`RoutingRequestV2.target_nets` limits routing to named nets. Each net represented in
`target_endpoints` uses those exact pads as its targets. Other copper still participates in
geometric clearance checks. With `previous_routing`, nets outside the target set retain
their copper. `local_window` bounds a counterfactual reroute. Layer hints and priced
channel regions guide the reference router.

`coopt-v2 slice-benchmark PROJECT --perturbed --out-dir DIR --validate` compares
the starting placement, the HPWL translation baseline, and the counterfactual loop on
BoardC. All arms start from the same board with unlocked saved traces, vias, and filled
copper cleared. The slice covers the USB chain, all three SPI nets, and nine exact power
decoupling pairs. The USB connector retains its original fixed board-edge pose and its
mechanical courtyard overhang. Copper remains subject to the board outline.

The output includes `comparison.json`, the three independent audit reports,
`winner.epcb2`, and the format validator report when requested. The independent
auditor checks placement and copper across the board and reports connectivity in
the declared endpoint scope.

## 6. Phase 3 joint placement

`coopt-v2 place-benchmark PROJECT --mode fresh --scramble --out-dir DIR --validate`
starts from overlapping movable blocks. Use `--mode optimize` without `--scramble`
for incremental placement. The benchmark resolves the USB stages, keeps the
inferred sensor packs rigid, and treats other inferred functional groups as
elastic. The inferred USB group on BoardA has an internal overlap and the
inferred BoardB group spans the entire board including its fixed header.
Explicit rigid groups passed to the engine retain their contract semantics.

`PlacementRequestV2` accepts `mode`, `seed`, `time_budget_s`, and
`rigid_edge_unlocks`. The default optimize mode hints the previous anchors
and penalizes motion. A local window selects blocks by member centres and
freezes other blocks. Fresh mode repacks all movable blocks independently
of the previous plan. Its initial seed projects net and zone attraction
targets onto unoccupied sites, placing capacitors near their power pins.

The single-worker CP-SAT model uses a 0.1 mm translation pitch (0.05 mm
in local windows), micron coordinates for constraints and full-precision
template offsets on extraction. Per-member boxes cover both courtyards
and protruding pads. Polygon exclusion uses conservative rectangular
covers, so tight polygonal interlocks can have fewer available poses.
Escape halos can shrink to zero. A second bounded solve on large full
boards tries a stricter electrical neighbourhood without discarding the
global incumbent. Exact placement and copper checks guard the returned
plan. A verified fallback is reported in `warnings`. If no candidate
passes, the engine raises `NoLegalPlacement`.

A proof cut snapshots `blocking_poses` as component ID to
`(x_mm, y_mm, angle_deg)` at observation time. At least one blocker must
leave its ±0.25 mm box or change orientation. The orchestrator can try
`joint_window_cpsat` on persistent witnesses and proof cuts. The independent
route audit decides acceptance, including optional alignment polishing.

Placement outputs include `placement.epcb2`, `placement.json`, `benchmark.json`
and a reloaded-board `audit.json`. The alignment scores bracket the optical
pass alone. Use `coopt-v2 slice-benchmark PROJECT --perturbed --placer cpsat
--out-dir DIR --validate` for the three-arm BoardC routing comparison.
Both commands save `lceda-validation.json` when validation succeeds.

## 7. Phase 4 routing and full-board runs

In `rust/coopt-router-rs`, run `cargo test --offline` and
`cargo build --release --offline`. The binary accepts `--describe`,
UTF-8 JSON on standard input/output, and optional `--input` and `--output`
file paths. Both routing CLI commands accept `--router auto|rust|reference`.
Auto checks the release and debug builds in that order, then uses the Python
reference engine if neither is available. Explicit Rust selection fails
when the binary is missing. Subprocess errors propagate to the caller.

`coopt-v2 run PROJECT --placer cpsat --router rust --out-dir DIR --validate`
starts from the Phase 3 benchmark contract, clears unlocked routing and fills,
and proposes a placement that avoids stranding pads inside copper exclusions.
The original board geometry and net rules govern routing and independent
audit. Local placers can use a CP-SAT seed for fresh or illegal layouts.
The run defaults to optimize mode, three rounds and a 30-second search budget.
Placement, audit, serialization and validation can add wall time.

The winner is reloaded and audited before the CLI writes `audit.json` and
`coopt_v2_report.json`. Check `audit.unconnected_endpoints`,
`audit.unrouted_nets`, differential pair and decoupling reports for remaining
Tier 1 failures. A successful format check alone does not establish electrical
connectivity. Routing metrics describe the winning routing invocation, which
may cover only a local trial. Use the reloaded audit for board-wide metrics.
Compare the same arm's `elapsed_ms` in both slice `comparison.json` files
for end-to-end speedups.
