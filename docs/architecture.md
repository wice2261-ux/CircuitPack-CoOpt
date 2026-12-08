# CircuitPack-CoOpt 架构与接口规范（M0 基线）

本文档定义 `CircuitPack-CoOpt` 的核心数据底座、`.eprj3` 读写语义以及开放式摆布协同插件接口（`Engine SPI`）。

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
