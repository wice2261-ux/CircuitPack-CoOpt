# CircuitPack-CoOpt 架构与接口规范（M0 – M4 验收基线）

本文档定义 `CircuitPack-CoOpt` 的核心数据底座、`.eprj3` 读写语义、开放式摆布协同插件接口（`Engine SPI`）、双向标准化硬件包（`.hwpack`）、双模 AI 约束编译层以及摆布双向协同调度闭环。

---

## 1. 单位与坐标约定

嘉立创 EDA `.eprj3` 底层存在两套长度量纲：
- **普通图元坐标与尺寸**（如 `COMPONENT.x/y`、`LINE.startX/endX/width`、`VIA.centerX/viaDiameter`）：底层存储单位为 **`mil`**（`1 mil = 0.0254 mm`）。
- **设计规则上下文**（`TRuleContext` 中的间距、线宽规则）：底层存储为**内部单位**（`1 unit = 10 mil = 0.254 mm`）。

为避免跨引擎计算误差，`BoardIR`、`ConstraintContract` 与 `Engine SPI` 内部**统一使用毫米（`mm`）**作为标准几何单位，仅在 `cpco.eprj3` 解析与回写边界执行精确换算。

---

## 2. `.eprj3` 无损流式读写机制

单个 `.esch2` / `.epcb2` 文件由多段 `DOCHEAD` 文档拼接而成（如内嵌 `SYMBOL`、`FOOTPRINT`、`DEVICE`、`FONT` 以及主文档 `SCH_PAGE` / `PCB`），每行记录遵循如下线格式：

```text
<header_json>||<payload_json>|
```
（当载荷为空时为 `<header_json>|||`。）

`cpco.eprj3` 采用 **Record-Stream Preserving（记录流保真）** 策略：
1. 完整保留未知图元、内嵌字库/封装、原始 `ticket` 与行顺序；
2. 仅对目标 `PCB` / `SCH_PAGE` 文档段中发生变更的 `COMPONENT`（坐标 `x, y`、角度 `angle`、层 `layerId`）、`LINE`、`VIA`、`RULE` 等记录实施精准原地更新或成组增删（严守 `COMPONENT + ATTR + PAD_NET` 生命周期一致性）；
3. 写盘后调用 `lceda-pro format validate` 执行结构与引用核验。

---

## 3. 多维约束契约（`ConstraintContract`）

支持 6 类可量化约束原语：
1. **`module_group`**：硬件包模块分组，默认 `mode="rigid"`（刚性积木，保留经过实板验证的内部相对位姿，连续两轮收到拥塞反馈时允许边缘阻容 `±2.0 mm` 柔性微调），可选 `mode="elastic"`（弹性聚类）。
2. **`diff_pair`**：差分对定义（正负网络、穿通器件链路 `flow_chain`、目标线宽/线距、最大换层过孔数）。
3. **`decoupling`**：去耦电容到目标 IC 电源引脚的最大允许距离 `max_dist_mm`。
4. **`layer_policy`**：单面贴片 `top_only`、背面惩罚 `prefer_top` 及单器件锁层。
5. **`spatial_lock`**：固定坐标 `fixed`、板边锁定 `board_edge`、区域禁放 `forbid_zone`。
6. **`net_class`**：网络类线宽、安全间距与过孔规格。

---

## 4. 开放引擎插件接口（`Engine SPI`）

支持两种无侵入扩展方式：
- **Python SPI**：继承 `cpco.spi.PlacementEngine` / `cpco.spi.RoutingEngine`，或通过 `pkg.module:ClassName` 动态加载。
- **Subprocess JSON SPI**：任意语言编写的可执行程序，从标准输入（或 `--input` 文件）读取 `PlacementRequest` / `RoutingRequest` JSON，向标准输出（或 `--output` 文件）写入 `PlacementPlan` / `RoutingOutput` JSON。

其中 `RoutingFeedback` 结构化承载：
- `routed_ratio` / `unrouted_nets`
- `congestion_hotspots`（包围盒 `bbox_mm`、所在层、溢出度、挡路器件 `blocking_components` 与建议推开矢量 `push_vectors_mm`）
- `diff_pair_violations`（极性交叉或换层超限诊断及建议旋转动作）
- `decoupling_detours`（实际布线绕远告警）

---

## 5. 双向标准化硬件包（`.hwpack`）规范（M1）

每个 `.hwpack/` 目录为自包含、可直接复用的硬件模块包：

```text
<pack-id>.hwpack/
├── manifest.json          # 包元数据、分类、默认模式 (rigid/elastic)、对外端口 ports[]、私有网络 internal_nets[] 与 BOM
├── slice.esch2            # 自包含原理图切片（内联所需 SYMBOL/FOOTPRINT/DEVICE 段，过滤悬空 LINE，经 lceda-pro validate 0 error）
├── layout_template.json   # 以锚点器件为原点的毫米级相对位姿 (dx_mm, dy_mm, d_angle_deg) 与 PCB 封装/焊盘模板
├── constraints.json       # 包内逻辑位号表示的 ConstraintContract（含 rigid 宏块、去耦、差分穿通顺序、板边锁与网络类）
└── PACK_README.md         # 中文模块复用卡片（端口表、BOM 表、布局约束与一键装包命令）
```

### 关键工程机制
1. **无硬编码图拓扑聚类（`cpco.pack.clustering`）**：剥离全局电源/地超节点与高扇出共享总线后，以 USB 接口链、LDO/DC-DC 稳压器、传感器、MCU 与驱动器为种子吸收私有网络阻容，并结合 PCB 物理距离自动绑定去耦电容至最近同电源轨 IC 引脚、推导差分对穿通顺序（如 `USB1 -> D1 -> U9`）与板边锁。
2. **双流同步无冲突装包（`cpco.pack.installer`）**：同时扫描目标 `.esch2` 与 `.epcb2`，按需前置注入去重后的 `SYMBOL/FOOTPRINT/DEVICE` 库段；自动重排冲突位号、生成全新 16 位 hex 图元 ID 与 SCH↔PCB 一致的 `Unique ID`；对 `internal_nets` 自动施加实例前缀隔离，确保同一 `.hwpack` 多次安装进同一工程也不会发生内部网络短路；并同步合并改写后的 `cpco_constraints.json`。
3. **开源发布主动导出（`cpco.pack.exporter` + `cpco.viz`）**：支持在零依赖单文件交互式 HTML 勾选器（`selector.html`）的 2D PCB 拓扑图上勾选公开模块、切换 `rigid`/`elastic` 模式并导出 `selection.json`，由 `cpco pack-export` 一键生成「原工程 + `hwpacks/` + `HWPACK_INDEX.json` + `HWPACK_CATALOG.md` + `selector.html`」。

---

## 6. 双模 AI 与自然语言约束编译层（`cpco.llm`）

为兼顾无额外 API 费用开销（如 Codex / Google Antigravity 宿主订阅）与多模型厂商兼容性验证，提供三模统一入口：
- **`rule`（默认离线确定性模式）**：内置中英文自然语言约束编译器，支持全部 6 类约束原语解析，并与 `BoardIR` 交叉校验器件位号与网络存在性，强制保持 `preserve_schematic_pins = true`。
- **`harness`（Agent 宿主协作模式）**：通过 `--emit-prompt` 输出紧凑工程摘要与契约 Schema，再通过 `--apply-json` 校验并合入宿主 Agent 生成的结构化补丁，零 API Key 开销。
- **`api`（OpenAI 兼容 HTTP 客户端）**：基于 Python 标准库 `urllib.request`，零额外依赖，内置 OpenAI / DeepSeek / Qwen / GLM / Kimi / 豆包 / MiniMax / Ollama 预设端点并记录 Token 与耗时遥测。

---

## 7. 摆布双向协同调度闭环与引擎热插拔（`cpco.orchestrator` & `cpco.engines`）

为保证“**先跑通全链路闭环与总验收，再按需无痛升级满血求解引擎**”，系统严格解耦调度/评分/回写层与算法引擎层：
1. **稳定底座层（`cpco.orchestrator` + `cpco.eprj3.writer` + `cpco.viz`）**：
   - `CoOptOrchestrator` 固定执行 `Iteration 0`（初始布局基线评测）与 `Iteration 1..N`（`PlacementEngine` ↔ `RoutingEngine` ↔ `RoutingFeedback` 双向迭代），强制维持 `preserve_schematic_pins = true`；
   - `evaluate_iteration` 以引擎无关方式统一量化布通率、硬约束违例（重叠/禁布/越界/锁层）、去耦达标率、差分违例、拥塞热区、总走线长与过孔数并计算 `0–100` 综合得分；
   - 最优轮次回写 `.epcb2` 时支持 `replace_unlocked=True`，仅替换未锁定铜皮走线/过孔并同步清理引用已删走线的 `TEARDROP`，保证 `lceda-pro format validate --lenient` 零错误；
   - 自动输出 `coopt_history.json` 与零依赖单文件交互式 HTML 迭代看板 `report.html`。
2. **可插拔基线引擎（`cpco.engines`）**：
   - 内置纯标准库极简 `MinimalPlacementEngine`（`builtin`）与 `MinimalRoutingEngine`（`builtin`），可在 1–2 秒内跑通 61 器件真实工程闭环；
   - 后续接入满血摆放/布线引擎时，仅需实现 `PlacementEngine` / `RoutingEngine` 接口（或提供标准 JSON CLI）并通过 `--placement-engine` / `--routing-engine` 挂载即可无缝替代。

---

## 8. 统一评测榜单、原生 DRC 桥接与四大验收案例（M4）

- **开放插件示例与 Benchmark（`plugins_examples/` & `cpco.benchmark`）**：提供 Python SPI 示例（`SpreadPlacementEngine`）与零 `cpco` 依赖的跨语言 JSON CLI 示例（`cli_json_router.py`）；`cpco benchmark` 在同一板与同一 `ConstraintContract` 下统一跑分、排序并生成 `benchmark_results.json`、`BENCHMARK_SUMMARY.md` 与单文件交互式排行榜 `benchmark.html`。
- **原生 `PCB_Drc` 桥接（`cpco.eprj3.drc_bridge` & `cpco drc`）**：检测到桌面编辑器可见会话时调用 `eda.pcb_Drc.check` 汇总原生违例；离线无 GUI 会话时诚实回报 `editor_disconnected` 并自动给出 `lceda-pro format validate` + `BoardIR` 几何预检结果，绝不伪造 DRC。
- **3 块基准板 × 4 大验收案例（`benchmarks/`）**：仓库内置 `BoardA_USB_Power`（2 层）、`BoardB_MCU_Base`（2 层）与 `BoardC_IMU_4L`（4 层 61 器件）三块全零错误真实工程，通过 `python benchmarks/run_acceptance.py` 一键复现全部 4 项核心验收。
