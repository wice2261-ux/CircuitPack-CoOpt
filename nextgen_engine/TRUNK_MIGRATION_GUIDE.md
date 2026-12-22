# 主干 `cpco` 协议迁移与引擎接入指南 (`TRUNK_MIGRATION_GUIDE`)

> 本文档说明主项目 `src/cpco/`（当前主干 M0–M4 基线）如何平滑吸收独立研发的 **`CoOpt-v2`**（`nextgen_engine/`）核心能力。所有改动均设计为**向下兼容扩展**，不会破坏主干现有的 `.hwpack`、`cpco benchmark`、4 个官方验收案例或旧版 v1 插件。

---

## 一、迁移策略总览（两条可选路径）

| 路径 | 改动成本 | 适用场景 | 效果 |
| :--- | :---: | :--- | :--- |
| **路径 A · 零侵入外挂桥接（最快）** | 极低（仅 1 个薄适配器类） | 立即在主干 `cpco benchmark` 中把 `CoOpt-v2` 作为独立参赛/对照插件跑分 | 通过现有 `PlacementEngine` / `RoutingEngine` SPI 包装 `CPSATPlacementEngineV2` 与 `RustRoutingEngineV2`；局限是 v1 `BoardIR` 仅含 `bbox`，无法利用凹板框多边形、类型化端点和三档 `witnesses[]` |
| **路径 B · 协议升级至 v2（推荐）** | 中等（4 处向下兼容字段补齐） | 把 `CoOpt-v2` 设为默认主力引擎，完整解锁精确多边形、6D 差分穿通、Benders 容量割、能力协商与两级极低 Token Agent | 保留 v1 所有旧字段与旧插件兼容，主项目完整升级为「Python CP-SAT 规划脑 + Rust 高速精确几何布线核」双核架构 |

---

## 二、路径 B：主干 `src/cpco/` 所需的 4 处核心协议增量

### 1. `src/cpco/ir/board.py` & `src/cpco/eprj3/reader.py`（精确多边形几何）
- 在 `BoardIR` 中新增可选字段（默认值兼容旧 JSON）：
  - `geometry_regions: list[GeometryRegion] = []`（覆盖真实板框含圆角/凹边、槽孔 `cutout`、禁布区 `keepout` 及已灌铜区 `copper_zone`，记录 `exact: bool` 与 `approximation_tol_mm`）；
  - `active_copper_layers: list[int] = [1, 2]` 与 `plane_layer_nets: dict[int, str] = {}`（如 4 层板 `BoardC_IMU_4L` 的 `{15: "GND", 16: "GND"}`）；
  - `default_clearance_mm` / `default_track_width_mm` / `default_via_drill_mm` / `default_via_diameter_mm`。
- 在 `ComponentInstance` 中新增 `courtyard_polygon_mm` 与 `courtyard_source: "footprint" | "pad_envelope"`（缺失 layer 48 时由焊盘外包络 + `0.25 mm` 确定性兜底）；在 `PadInstance` 中补齐 `is_through_hole`、`hole_mm`、`angle_deg`、`corner_radius_mm`、`layer_ids`。
- 复用 `nextgen_engine/python/coopt_v2/adapters/paths.py` 与 `eprj3_v2.py` 中的 `path_to_polygons_mm` 即可一步到位解析 `R` 圆角矩形、`CIRCLE`、`ARC`/`CARC` 与多环孔洞。

### 2. `src/cpco/ir/constraints.py`（类型化端点 + 宏观分区 + 法学衡平豁免）
- 新增 `TypedEndpointRef(comp_id, designator, pad_number, pad_id, net, role)`：
  - 在 `DiffPairConstraint` 增加 `stages: list[DiffPairStageRef]` 与 `endpoint_refs`，彻底消除多通道 ESD（如 `D1`）或双排 Type-C（`USB1`）仅靠器件名产生的穿通歧义；
  - 在 `DecouplingConstraint` 增加 `cap_endpoint`、`target_endpoint` 与可选 `max_routed_len_mm`（严格区分“焊盘几何距离”与“实际供电走线长度”）。
- 新增 `ZoneHint`（Pass 0 城市规划分区/信号流轴/热隔离提示）与 `EquityWaiver`（Pass 4 Level 2 衡平法庭个案豁免，带 `verified` 审计标志与 `case_signature`）。
- 保留 `preserve_schematic_pins: Literal[True] = True` 不可变硬约束。

### 3. `src/cpco/spi/models.py`（可复验冲突证据 + 通道定价 + 联合求解上下文）
- 在 `RoutingFeedback` 新增：
  - `witnesses: list[ConflictWitness]`（包含稳定 `signature`、三档 `evidence_level`: `HEURISTIC_CONGESTION` / `OBSERVED_GEOM_VIOLATION` / `CAPACITY_CUT_PROOF`、`demand_mm` / `capacity_mm` / `overflow_mm`、`pose_digest`、`assumptions`、`blocking_comp_ids`）；
  - `channel_loads: list[ChannelEdgeLoad]`（交通经济学边拥堵价格 $\lambda_e$）与 `relocation_quotes: list[RelocationQuote]`（科斯拆迁报价）；
  - `connected_endpoints` / `total_endpoints` / `unconnected_endpoints`（端点级连通性，杜绝 `routed_ratio` 掩盖共享总线单端断连）。
- 在 `PlacementRequest` 新增 `previous_placement`、`mode: "optimize" | "fresh"`、`rigid_edge_unlocks`、`benders_cuts: list[BendersCut]`、`local_window`、`time_budget_s`、`seed`。
- 在 `RoutingRequest` 新增 `previous_routing`、`local_window`、`target_nets`、`target_endpoints`、`layer_hints`、`channel_loads`、`channel_prices`、`channel_regions`、`time_budget_s`。

### 4. `src/cpco/spi/engine.py`（能力协商 `describe()` 与 Rust 加速核接入）
- 为 `PlacementEngine` / `RoutingEngine` 增设默认 `describe() -> EngineCapabilities`（旧插件自动返回保守 v1 能力集合，新插件显式声明 `supports_polygon_regions` / `supports_typed_endpoints` / `supports_coupled_diff_pair` / `supports_4layer_plane_fanout` / `supports_benders_cuts` / `supports_local_window`）。
- 调度器运行前调用 `assert_capabilities_compatible(capabilities, board, contract)`，防止旧插件静默忽略精确凹禁区或成对差分换层等硬约束。
- 在内置别名表中注册：
  - `cpsat` → `coopt_v2.placer.CPSATPlacementEngineV2`
  - `rust` → `coopt_v2.router.RustRoutingEngineV2`（自动探测 `coopt-router-rs`，缺失二进制时回退至 `ReferenceRoutingEngineV2`）

---

## 三、独立审计器与评估口径升级建议

建议把主干 `src/cpco/orchestrator/metrics.py` 的单一加权分 `composite_score` 升级为 **`AuditReportV2` 的法学三层词典序评估**：
1. **Tier 0（宪法硬红线）**：引脚网表保真、零封装重叠、精确板框内、零禁布违例、零固定件/锁定铜违例、**真实 `STRtree` 铜皮/焊盘/过孔净距 DRC = 0**；
2. **Tier 1（基本法强约束）**：**端点级物理铜连通性**、单面策略（含已审计 `EquityWaiver`）、差分穿通链/极性交叉/过孔数、去耦双口径（几何距离 + 实际走线长度）、`rigid` 模板保真；
3. **Tier 2（习惯法软目标）**：总走线长度、过孔数、背面器件数、模板漂移均值、TeX 光学对齐评分。

---

## 四、依赖与构建变更清单

- **Python 依赖**（`pyproject.toml`，全预编译 wheel，总计约 50 MB）：
  - `shapely>=2.0`、`numpy>=1.26`、`ortools>=9.10`（与现有 `pydantic>=2.0` 一起构成规划大脑）。
- **Rust 加速核**（可选，无编译器环境自动降级到 `ReferenceRoutingEngineV2`）：
  - 目录：`nextgen_engine/rust/coopt-router-rs/`
  - 依赖：`rstar = "0.12"`、`serde = "1.0"`、`serde_json = "1.0"`
  - 编译：`cargo build --release --offline`（产物：`target/release/coopt-router-rs.exe`）。
