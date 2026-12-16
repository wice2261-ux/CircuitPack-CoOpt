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

JLCEDA Pro `REGION` records with `regionType: "PROHIBIT"` map `prohibitType` to
`prohibit_types`. Flags are case-insensitive and combine by union on applicable layers.

| Flag | Prohibited geometry |
| --- | --- |
| `COMPONENT` | Component footprints and courtyards only |
| `TRACK` | Tracks and their track/pad teardrops (`derived_teardrop`) |
| `VIA` | Vias only |
| `COPPER` | Filled `copper_zone` geometry (`is_filled=True`), including `derived_fill` pours and `fixed_copper` solids. Tracks, vias, components and `derived_teardrop` remain allowed. |
| `FILL` | Solid fills (`fixed_copper`) only |
| `[]` | All primitive kinds (legacy catch-all) |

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
   - Every track segment expanded by `width_mm / 2` and every via by `diameter_mm / 2` checked against `board_outline`, `cutout`, the respective `TRACK` or `VIA` keepouts (including empty flag lists), and all different-net pads/tracks/vias with clearance threshold (`net_class.clearance_mm` or board default).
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
reference engine if neither is available and the request passes capability
negotiation. Explicit Rust selection fails
when the binary is missing. Subprocess errors propagate to the caller.

`coopt-v2 run PROJECT --placer cpsat --router rust --out-dir DIR --validate`
starts from the Phase 3 benchmark contract, clears replaceable routes and derived fills,
and proposes a placement that avoids stranding pads inside track exclusions.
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


## 8. P0-A physical rules and release checks

The schema remains 2.0. Python resolves the native inventory, contract and
optional named fabrication preset into the routing message's top-level
`resolved_rules`. Native ranges and mandatory limits intersect. Fallback
values fill gaps. The plated-hole clearance applies to both same-net and
different-net plated holes in addition to their respective process rules.
A disabled spacing check never authorizes intersecting drill solids.
An unknown SAFE layout or solder-mask sentinel leaves the audit unresolved.
An empty authorized span list permits no new vias. A missing span list on
a legacy request leaves through vias available. Rust generates only through
vias and requires resolved rules for requests containing native rules or a preset.

Source snapshots precede route cleanup. Placement mode, retention and
evidence policy are independent. Removing source routing evidence keeps
protected fingerprints. Without a repair window, local repair conservatively
retains existing routes. Unused inner lands never shorten the drill span.
Layer policies are matched by operation, net and region, with contract
entries following and overriding board entries. Legacy plane assignments
apply only when there are no operation policies.

Routing engines advertise semantic tokens separately from optimization
capabilities. The Rust driver supports `manufacturing_rules.v1`,
`drill_geometry.slot.v1`, `layer_operation_policy.v1`,
`preserved_features.v1` and `writeback_expressibility.v1`. The reference
engine supports protected objects and ordinary through-via writeback.
Both routers also require and advertise `certain_connectivity.v1` and
`length_metric.trace_2d.v1`. The Rust optimization token `delta_transactions.v1`
is informational.
Requests needing missing semantics fail before search.

The full benchmark writes `winner.candidate.epcb2`, independently reloads
and audits it, then atomically replaces `winner.epcb2` after semantic
comparison. A failed check leaves the prior winner intact. A partial
result with unresolved manufacturing checks carries no manufacturing
certification.

In `coopt_v2_report.json`, `timing_profile_ms` aggregates route calls,
including rejected trials. The two byte counts are payload sizes.
`spawn_transport_ms` measures the subprocess round trip and includes Rust
parse, world construction, search and connectivity. The phases overlap.
Use `total_wall_ms` for overall elapsed time through report preparation.

## P0-B consistency

`Contractv2.length_metric` defaults to `trace_centerline_2d`. Other metric
names are reserved for engines advertising their corresponding semantic token.
The distance graph projects pad and via centres onto traces, splits trace
crossings and T junctions, and propagates taps through parallel contact
intervals. Arc offsets use analytic arc length. Offsets are rounded to
1e-9 mm before summation. Height and internal pad travel have zero cost.
Pours can connect islands electrically but cannot shortcut a measured path.

`connected_endpoints` counts the strict graph. Historical ambiguous contacts
contribute only to `compat_connected_endpoints` when both original geometries
and poses match. The audit separately reports layer clearance failures,
cross-layer trace projection events, typed polarity errors and bypasses
that survive removal of a required stage. Projection events incur no penalty.

Run the routing binary with `--inspect` and a routing request over stdin to
inspect the supplied previous routing, or board copper if omitted, without
running search. The response contains canonical pad partitions, physical
islands, evidence, constraint results, trace distances and uncertainty flags.

`Feedbackv2.solve_status` defaults to `unverified`. A search may exhaust
its budget or candidates without proving infeasibility. The full benchmark
checks defect keys against the source and verifies the serialized candidate
against the in-memory solution. Only a reloaded, strictly connected solution
with verified manufacturing and passing constraints receives `BestComplete`.
A safe partial solution reports its inherited and resolved defects.

## P0-C search and escape

`NetClassV2.independent_branches` defaults to false. When true, escape
allocation excludes shared via candidates and joint pad launches for that
class. Explicit endpoint intent can further restrict sharing. A planar
channel price applies to `channel_region_layers[edge_id]`. Older requests
can supply the layers in matching `channel_loads[].layer_ids`. With no
layer evidence the price applies across the stack.

Both new feedback fields are optional for older producers.

- `route_failures` defaults to an empty list. Each record identifies the
  net, failure code, attempt-level `solve_status`, expanded nodes, closest
  distance and minimum observed margin in mm. Unmeasured distances are
  null. Each sampled copper blocker has an object ID, net, layer ID and
  positive clearance deficit in `gap_mm`. A negative `min_margin_mm`
  represents a shortfall. Attempts in the selected pass can fail even
  when subsequent repair connects the net. Use the certified partition
  to evaluate final connectivity.
- `search_metrics` defaults to an empty dictionary. `expanded_nodes` and
  `anchor_count` accumulate across passes and retries. `peak_labels` is
  the maximum arena size in one search. `escape_commits` and
  `escape_rollbacks` include work in discarded negotiation passes.

Resource and time limits report `budget_exhausted` or
`candidate_truncated`. Reservation conflicts report `search_exhausted`
and unknown rules report `unverified`. Search failures never authorize
permanent cuts. The router only issues a geometric seal witness after
an independent keepout check and evidence screening.

## P1-A local edits and search

The Rust engine advertises three optional optimization capabilities.
Existing requests and the routing result schema remain valid.

- `boundary_ports.v1` allows an authorized straight track to be clipped at
  the edges of `local_window`, including a track with both ends outside.
  The result contains ordinary tracks with new IDs for the exterior stubs.
  The router records the surviving certain components before staging a
  cut and reconnects distinct islands of the original branch. Ports stay
  internal to the transaction. Arcs, body-only overlaps, boundary vias,
  protected copper and untargeted nets retain their original geometry.
- `leaf_ripup.v1` permits bounded retries of unresolved endpoints after
  negotiation. A retry considers up to two blocking nets, one at a time.
  The victim path and the displaced branch commit together after DFM,
  endpoint partition, shared-resource and constraint checks. The phase
  uses at most half the remaining search budget, capped at two seconds,
  with a 200 ms deadline per attempt. Existing copper remains protected
  under `preserve_existing`.
- `pareto_s2.v1` enables a local retry for difficult repairs and constrained
  lengths. Each node and incoming heading retains up to four alternatives
  trading cost, via count and planar length. The limits are 4,000 expansions,
  24,000 labels and 250 ms or the remaining caller budget, whichever is
  shorter. An unsuccessful search that discarded a nondominated label
  reports `LabelTruncated` with `candidate_truncated`.

The optional integer counters in `feedback.search_metrics` include
`leaf_ripup_attempts`, `leaf_ripup_commits`, `leaf_ripup_rollbacks` and
`s2_invocations`. Attempts include candidates rejected by the impact
check. Every attempt counts as one commit or one rollback. S2 invocations
include length retries and local searches even when the result is discarded.

## P0-D routing and solution selection

`Contractv2.with_length_budget(source, target, max_routed_len_mm, max_dist_mm=...)`
returns a contract with a typed same-net point pair in `decoupling`. The
geometric limit defaults to the routed limit. The supported length metric
is `trace_centerline_2d`. A physical-length retry can use two legal through
vias. Before commit the router measures all affected pairs on the transaction
view, including intermediate taps. It rejects increases to existing measured
lengths. If the best legal connection still exceeds its budget, the final
`decoupling_detour` witness carries both endpoint references, constraint ID,
actual and allowed lengths, excess in mm, and observed blocker IDs. An
unmeasurable audit result has null length and excess.

Differential stages and explicitly declared extra pads share the per-lane
via allowance across the whole chain. The dedicated transaction checks
polarity, stage order, bypasses and strict connectivity. A request selecting
only one polarity preserves both lanes.

Reports expose `solution_states`, `counterfactual_trials` and
`hotspot_schedule`. A trial records its decision, rejection reason and
score and defect deltas. The scheduler charges actual wall time in ms.
Each round serves up to four local clusters. Two unsuccessful trials
trigger a one-round cooldown. Frozen source defects are matched by identity
and severity. A working branch is private. A safe partial solution can
inherit defects. Complete publication also requires strict connectivity,
zero Tier 0 and Tier 1 violations, verified manufacturing checks and matching
semantic digests after serialization and reload.
## P1-B local placement and private trials

`Contractv2.mobility_policies` defaults to an empty list. Each `MobilityPolicy`
identifies a component by `comp_ref` or resolved `comp_id`. A fixed component
keeps its source pose. A rigid member follows its template. An elastic member
can be individually unlocked without a passive prefix or hull test. A free
component can move independently. Physical locks still apply. Unspecified
members retain the existing edge fallback rules. The inclusive
`allowed_translation_region` constrains the component origin, `max_drift_mm`
bounds Euclidean displacement from the source and `allowed_rotation=false`
preserves the source angle. `electrical_dependencies` adds affected net names.

Local scoring shares one padded witness window across proposals and the
incumbent. The lattice retains its board origin. Window boundaries cannot
certify permanent capacity cuts. Diagnosis selects routing only, an elastic
`micro_perturb_2d` translation, or structural repacking. Micro moves minimize
squared displacement over clearance and mobility half-spaces within a disk.
Placement legality and circular proximity bounds are checked before routing.

A rejected safe placement can seed a private `WorkingBranch` after a reduction
in crossings, boundary or keepout defects, decoupling excess, or local overflow
(over 0.05 mm). At most two follow-ups share the slice and trial budgets.
Each depth-two log records `working_branch_depth=2` and a zero-based
`parent_trial_index`. Only a combined improvement over the unchanged
`BestSafePartial` passing source-relative checks can be promoted.
`solution_states.depth_two_trials` counts these attempts. After promotion or
rollback, `working_branch` is null.

## P2 benchmark entry points and B-class extensions

`build_placement_request` and `run_full_benchmark` take a keyword
`contract_mode` and an optional `explicit_contract` of type `Contractv2`.
The full benchmark records `contract_mode` alongside the resolved contract
in its JSON report. Existing CLI invocations retain the default mode.

- **Fixture-Assisted** (`fixture_assisted`, default) applies the historical
  pack, pin assignment and edge overhang corrections to the resolved copy.
  Use this entry for comparisons with previous benchmark runs.
- **Generic Contract Benchmark** (`generic`) resolves the supplied contract
  against board identities. When omitted, the source board goes through
  `resolve_contract_v2(source)`. Neither path invokes fixture corrections.
  Use explicit typed endpoints and `MobilityPolicy` entries to express
  design intent for cross-board tests. An explicit contract replaces default
  extraction and remains unchanged in the caller.

Both modes use the same routing retention, evidence and audit rules.
Under designator or net renaming, rigid transforms and record shuffles,
compare native rule interpretation, constraints, protected geometry,
certain connectivity and constructed defect detection. Compare search
outcomes under equal budgets. Route geometry may differ.

`contract_mode` belongs to benchmark preparation. Engines consume the
resolved `Contractv2.mobility_policies` under the P1-B rules above.
`scoped_master_slave` is an optional local optimization. The master varies
two to four movable blocks within a hard window. The slave routes affected
nets within that window. Both use the current request types. A failed pose
can be excluded for the remaining local iterations. Only
`CAPACITY_CUT_PROOF` evidence can promote a persistent cut. A candidate
must improve the independent audit without new or worsened source defects.
These extensions add no mandatory semantic capability.

The v2.0 subprocess exchange continues to send full JSON requests.
The future session boundary reserves `session_id`, `base_digest`,
`world_revision` and `rule_digest` for responses and `expected_revision`
for delta, evaluation, commit and rollback requests. No engine sends or
requires these fields today. Persistent sessions, shared memory and
binary transport remain deferred pending profiling.
