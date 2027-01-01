# CircuitPack-CoOpt · 电路包与摆布协同引擎

> 面向 **嘉立创 EDA 专业版（`.eprj3` + `lceda-pro` CLI）** 的双向标准化硬件包生态、Python/Rust 双核跨学科摆布协同求解引擎，以及开放 Engine SPI 插件框架。  
> 参赛话题：`#嘉立创EDA AI生态热身赛`

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-CoOpt_Router_RS-DEA584.svg)](nextgen_engine/rust/coopt-router-rs)
[![JLCEDA Pro](https://img.shields.io/badge/JLCEDA_Pro-4.1.126%2B-1D5EFF.svg)](https://lceda.cn/page/download)

---

## 一、项目背景与核心架构

在基于嘉立创 EDA 专业版的硬件研发中，开源工程复用与 PCB 摆布之间长期存在两大断层：

1. **开源参考难以标准化流转**：现有 AI 工具阅读参考工程后多停留于文字总结，难以把电源、USB、传感器等成熟子电路连同其隐含物理约束（去耦电容距离、差分对穿通顺序、禁布区、刚性紧凑排布）提取为自包含模块；开源作者发布时也缺少一键勾选并打包标准模块的工具。
2. **PCB 摆放与布线割裂**：传统自动布局/布线缺乏电路语义与多维约束；而纯靠大模型逐点“许愿式”画板则 Token 开销极高、几何合法性难以保证。

**CircuitPack-CoOpt** 采用 **「纯 0-Token 确定性 Python/Rust 双核求解托底 + 低 Token 三段式 Agent 语义编译与冲突仲裁 + 独立物理审计与原生重铺门禁」** 架构，全程严守原原理图引脚网络、绝不擅自改引脚：

```mermaid
flowchart LR
    A[".epro2 / .eprj3<br/>+ 自然语言约束"] --> B["双向硬件包 (.hwpack)<br/>反编译 ↔ 无冲突装包 ↔ 勾选发布"]
    B --> C["BoardIRv2 +<br/>ConstraintContract"]
    C -->|"Stage 1 上游语义编译<br/>(off / rule / api / harness)"| D["CoOpt-v2 双向协同调度器<br/>(OR-Tools CP-SAT + 反事实局部联立)"]
    D <-->|"PlacementEngine / RoutingEngine SPI"| E["Rust 核心路由器 (coopt-router-rs)<br/>软重叠协商 PathFinder · 影子定价<br/>连续推挤 · 负空间密度场 · 原子交换链"]
    D <-->|"Stage 2 中游冲突仲裁<br/>(两级 Advisor)"| F["物理证据边界 (U/L 双层近似)"]
    D --> G[".epcb2 无损回写 +<br/>lceda-pro 原生重铺 / format validate / PCB_Drc"]
    G -->|"Stage 3 下游审计与单调防退化修订"| D
```

### 核心技术亮点（Route A 跨学科状态空间联合求解）
- **双层近似与物理证据边界（U/L 纪律）**：严格区分放宽近似层 U 与受限搜索层 L，仅基于可靠放宽证据做剪枝，绝不错误拉黑可行解。
- **稀缺通道影子定价 + 真·软重叠协商 PathFinder**：先通再好（Phase 1 物理可行性与 Phase 2 线长/过孔拉紧严格分离），在 Rust 内核中用拉格朗日稀缺度价格驱动多网络拥塞协商。
- **力学连续推障与器件反推**：布线阶段连续推挤冲突铜皮并回传结构化 2D 最小范数推力（`force_pushes`），由摆放端自动微移/旋转让出通道。
- **负空间连续密度场 + 原子有界交换链 + 局部精确联立**：CP-SAT 软走廊预留、Rust 事务级多网资源交换链（`swap.rs`）与局部多块联合精确求解（`local_exact.py`），全部 5 项机制均通过 ON/OFF 消融实验实证准入。
- **独立物理审计 + 原生无头门禁**：所有成果均经独立 `audit_board_v2` 几何物理审计、`lceda-pro --headless` 原生铺铜重建（`rebuildAllCopperRegions`）、`format validate`（0 error）及可选原生 `PCB_Drc` 复验。

---

## 二、目标验收表与真实完成状态（G1–G6）

| 编号 | 级别 | 权重 | 核心目标 | 当前状态与实测佐证 |
| :--- | :---: | :---: | :--- | :--- |
| **G1** | P0 核心 | 20% | `.eprj3` 读写底座与 CLI 桥接 | ✅ **已完成**：`.epro2` 导入、`BoardIRv2` 无损读写、`lceda-pro --headless` 原生重铺与 `format validate` 0 error 全通 |
| **G2** | P0 核心 | 20% | 双向标准化硬件包与约束契约 | ✅ **已完成**：`case2_hwpack_roundtrip` 全链路通过（反编译 2 包 → 3 次刚/弹性安装 18 SCH/PCB 器件、38 库段、0 警告 → 协同优化 → 勾选导出 4 包 + HTML 选型页） |
| **G3** | P0 核心 | 25% | 多因素摆放 + 摆布双向协同默认引擎 | ✅ **超额完成**：Python/Rust 双核 CoOpt-v2（M1–M6 + Route A A1–A4），纯 0-Token 在 BoardA/B/C 三板 L5/L7 全部达到 **100% 满连通 + 0 Tier-0 硬违例 + 原生重铺一致** |
| **G4** | P0 核心 | 15% | 开放引擎插件接口（Engine SPI）与评测基准 | ✅ **已完成**：Python SPI + 跨语言 JSON CLI 协议、`case4_spi_plugin_benchmark` 全绿、L0–L7 阶梯验收与外部公平对照框架 |
| **G5** | P0 核心 | 10% | 测试案例与多模型兼容实测 | ✅ **已完成**：4/4 官方验收案例全绿；同一 Wave 3 版本完成 **3 家异构大模型**（DeepSeek `api`、Gemini `Antigravity Harness`、GPT `Codex CLI Harness`）三板完整三段闭环对照（归档见 [EXP_AB_REPORT.md](outputs/exp-ab-3models-and-scratch/EXP_AB_REPORT.md)） |
| **G6** | P1 进阶 | 10% | 原生 `PCB_Drc` 闭环与外部布线引擎桥接 | ✅ **已完成**：支持 `cpco drc --headless` 与 `cpco coopt --native-drc` 自动汇总原生 `PCB_Drc` 违例驱动二轮修复（实测将 BoardB 原生 DRC 错误 `6 → 4`）；已将 FreeRouting CLI v2.6.0（DSN/SES）封装为标准 SPI 后端（`freerouting`） |

---

## 三、真实基准实测数据（无手工夹具、全零格式校验错误）

完整结构化实测归档见 [outputs/route-a-final-report/ROUTE_A_FINAL_REPORT.md](outputs/route-a-final-report/ROUTE_A_FINAL_REPORT.md)（本机测试环境：JLCEDA Pro `4.1.126`、FreeRouting CLI `v2.6.0`、Rust release 单核 vs FreeRouting 20 核多线程）。

### 1. 外部公平对照（L5 纯布线：同清线起点 SHA-256、同规则、同 `audit_board_v2`）

| 基准板 | 引擎 | 状态 | 连通端点 | Tier-0 硬违例 | 真短路 / 最小间距 | 过孔数 | 线长 (mm) | 纯布线耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BoardA_USB_Power** | **CoOpt-v2 (0-Token)** | ok | **51/51 (100%)** | **0** | 0 | 12 | **155.7** | **0.34** |
| **BoardA_USB_Power** | FreeRouting v2.6.0 | ok | 51/51 (100%) | 54 | 0 / 0.1024mm | **4** | 198.1 | 5.16 |
| **BoardA_USB_Power** | JLCEDA Pro 原生 | timeout | — | — | — | — | — | 30.1（10% 取消） |
| **BoardB_MCU_Base** | **CoOpt-v2 (0-Token)** | ok | **52/52 (100%)** | **0** | 0 | 13 | **188.1** | **0.59** |
| **BoardB_MCU_Base** | FreeRouting v2.6.0 | ok | 52/52 (100%) | 108 | 0 / 0.1014mm | **5** | 236.5 | 4.78 |
| **BoardB_MCU_Base** | JLCEDA Pro 原生 | timeout | — | — | — | — | — | 30.1（93% 取消） |
| **BoardC_IMU_4L** (4层) | 原板人工设计参考 | ok | 244/244 (100%) | 46 | 0 / 0.1020mm | 149 | 1184.4 | — |
| **BoardC_IMU_4L** (4层) | **CoOpt-v2 (0-Token)** | ok | **244/244 (100%)** | **0** | 0 | 109 | **891.5–893.3** | 37.39（睿频） |
| **BoardC_IMU_4L** (4层) | FreeRouting v2.6.0 | ok | 244/244 (100%) | 162 | 0 / 0.1014mm | **76** | 1299.2 | **29.08**（20 核） |
| **BoardC_IMU_4L** (4层) | JLCEDA Pro 原生 | timeout | — | — | — | — | — | 180.2（3% 取消） |

> **客观说明**：CoOpt-v2 在三板 L5 上均实现 **100% 满连通 + 0 硬/软违例**，总走线长度比 FreeRouting 短 **21%–31%**、比 BoardC 原板人工设计短 **24.6%**（少 40 个过孔）；FreeRouting 在过孔数和 20 核并行纯布线速度上占优（其 Tier-0 均为零真短路的间距/线宽规则差，因导出的 `.dsn` 仅带默认 `10mil/6mil` 规则且实测最小间距约 `0.102mm < 0.15mm`）。在 **L7 摆布协同**中（含 BoardA 原位重叠解叠），CoOpt-v2 三板均达 **100% 满连通 + 0 Tier-0**，JLCEDA Pro 原生布局+布线在同预算内均超时取消。

### 2. 三大模型真 Agent 闭环横向对照（Wave 3 同版本：`off` vs DeepSeek `api` vs Gemini `harness` vs GPT `harness`）

基于统一预算（BoardA/B `45s`、BoardC `90s`），支持通过 **OpenAI 兼容 API（`--agent-mode api`）** 与 **文件交换式宿主 Harness（`--agent-mode harness`，零需购买原生 API Key 即可接入 Antigravity Gemini / Codex GPT）** 双通道驱动三段式闭环（全部 `Tier-0 = 0`、`ValErr = 0`，BoardC 全过原生重铺一致性验证；“可修原生 DRC”不含三块未改原板自带的 1 条 `Netlist Error`）：

| 基准板 | 分支（接入通道） | 连通端点 | 可修原生 DRC | 过孔 | 走线长度 (mm) | 实际移动器件 | 上游变更 / Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **BoardA** | `off`（0-Token 纯引擎） | 51/51 | **0** | 18 | 158.5 | 11/12 | 0 / `0` |
| **BoardA** | **DeepSeek (`api`)** | 51/51 | 2 | 21 | **149.3** | 12/12 | 4 项 / `4,740` (真实) |
| **BoardA** | **Gemini (`harness`)** | 51/51 | 3 | **11 (-39%)** | 158.8 | 12/12 | 3 项 / `1,436` (est) |
| **BoardA** | **GPT (`harness`)** | 51/51 | 2 | 20 | 233.5 | 12/12 | 5 项 / `1,396` (est) |
| **BoardB** | `off`（0-Token 纯引擎） | 52/52 | **0** | 13 | 204.8 | 1/11 | 0 / `0` |
| **BoardB** | **DeepSeek (`api`)** | 52/52 | **0** | **8 (-38%)** | **135.2 (-34%)** | 9/11 | 7 项 / `5,783` (真实) |
| **BoardB** | **Gemini (`harness`)** | 52/52 | **0** | 13 | **168.6 (-18%)** | 10/11 | 7 项 / `1,321` (est) |
| **BoardB** | **GPT (`harness`)** | 52/52 | **0** | **11 (-15%)** | **184.2 (-10%)** | 9/11 | 6 项 / `1,302` (est) |
| **BoardC** | `off`（0-Token 纯引擎） | 244/244 | **0** | 115 | 970.1 | 0/61 | 0 / `0` |
| **BoardC** | **DeepSeek (`api`)** | 242/244 | 7 | 112 | 877.9 | 0/61 | 0 项 / `1,292` (真实) |
| **BoardC** | **Gemini (`harness`)** | **244/244** | **0** | 118 | **951.5** | **3/61** | 5 项 / `2,737` (est) |
| **BoardC** | **GPT (`harness`)** | **244/244** | 3 | 121 | **896.6** | **5/61** | 27 项 / `2,919` (est) |

> **客观观察**：在 `BoardB` 上三家模型均主动将过约束的 11 器件刚性 MCU 包放宽为 `elastic`，使线长比纯引擎缩短 **10%–34%** 且全部保持 **0 可修原生 DRC**；在 `BoardC` 上 Gemini Harness 在移动 3 器件的前提下达成 **`244/244` + `0` 可修原生 DRC + 19/19 去耦全过**。完整对照与全部 Harness `.patch.json` 证据见 [EXP_AB_REPORT.md](outputs/exp-ab-3models-and-scratch/EXP_AB_REPORT.md)。

### 3. 制造级 DFM 与布线工艺治理（真实立创原生 `PCB_Drc` 清零实测）

在 `lceda-pro --headless` 真实原生 `PCB_Drc` 下，经 Wave 1–3 专项治理（封装多层机械特征导入、板边连接器朝外与插拔净空、中心线拓扑连通守卫、全盘焊盘中心吸附、45° 优先/仅兜底原生 `ARC`、可开关原生 `TEARDROP` `--teardrops/--no-teardrops`、真实焊盘板边/异网焊盘布局 DFM 与等长差分对），三板合计**可修复原生 DRC 报错从 `65 → 0` 全部清零**（每板剩余 1 条为已证实的未改动原板自带 `Netlist Error`）：

| 基准板 | 原生 DRC 总计（可修项） | 连通端点 / Tier-0 / 格式错误 | 焊盘中心命中率 | 原生 `TEARDROP` | 关键工艺验证 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BoardA_USB_Power** | `36 → 1` (**可修 `35 → 0`**) | `51/51` · `0` · `0` | `56.90%` | 41（可关） | `USB1` 底边 `0°` 朝外无阻挡 · 差分 `0.000 mm` 误差 |
| **BoardB_MCU_Base** | `22 → 1` (**可修 `21 → 0`**) | `52/52` · `0` · `0` | `56.82%` | 45（可关） | 焊盘板边 `2.690 mm` · `U3-OSC1 6.15 mm` |
| **BoardC_IMU_4L** (4层) | `10 → 1` (**可修 `9 → 0`**) | `244/244` (重铺一致) · `0` · `0` | `70.15%` | 174（可关） | `R5/C11/C12` 居中直连 · 45° 干净折角 · 差分 0 报错 |

### 4. 真·纯原理图 → 空白 PCB 全链路 + 高级 DFM/EMC 大满贯（Wave 4–7，零原版 PCB 文件复用）

区别于“在已有原板上清线或打散”，系统已打通原生 **「纯原理图（仅 `sch/`）→ `cpco sch-to-pcb` 新建空白 2/4 层 PCB → 自动板框/层栈/铺铜 → 原理图空间去耦自动归属 → 本体丝印框零冲突摆放（区分封装几何外形与位号文字）→ Agent Stage 1 语义规划（核心锚点 + 分级电源线宽 + 晶振禁铜区 + MEMS 传感底腹禁过孔）→ 双核摆布 + Rust 细间距主动降宽 → 空洞区自动补地孔 + 晶振外围包地线/护栏过孔 + 原生泪滴 → 原生重铺与 `PCB_Drc` 验收」** 全链路（彻底消除原板遗留幽灵禁铜区、原板铺铜复用与历史 `Netlist Error`）：

| 基准板 | 模式 | 新建层栈 & 板框 | 连通端点 | 丝印框重叠 / 传感底腹过孔 | 补地孔 / 晶振包地 (`孔/线`) | 关键硬件工艺验证 | 立创原生 `PCB_Drc` |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **BoardA_USB_Power** (12 元件) | **Wave 7 `rule`** | 2L `[1,2]` · 自动 `24×18 mm` | **51/51 (100%)** | **0** / — | **18** / — | `USB1` 底边朝外无阻挡 · 0 底层器件 · 2L 自动 GND 铺铜一致 | **`0 Error / 0 Warning` (`passed`)** |
| **BoardB_MCU_Base** (11 元件) | **Wave 7 `rule`** | 2L `[1,2]` · 自动 `23×17 mm` | **52/52 (100%)** | **0** / — | **12** / **2 / 0** | `OSC1` 全层禁铜区自动居中 · 0 底层器件 · 2L 自动 GND 铺铜一致 | **`0 Error / 0 Warning` (`passed`)** |
| **BoardC_IMU_4L** (61 元件) | **Wave 7 Gemini Stage 1 + 双核** | **4L `[1,15,16,2]` · `50×36 mm`** | **244/244 (100%)** | **0** / **`U5: 0, U10: 0`** | **36** / **6 / 4** | **纯单面 0 底层器件** · **4×IMU 共质心对称 2×2** · **8/8 颗 IMU 去耦按原理图归属贴紧** (`C11/C12→U6` `3.02/3.32 mm`) · **分级电源/地扇出线宽** (`5V=0.40 / GND=0.25 / 3V3=0.20 mm`) · **L15 完整地平面 0 切割** (`1457.6 mm²`，L1 顶层 `904.0 mm²`) · **266 原生泪滴** · **4L 重铺一致** | **`0 Error / 0 Warning` (`passed`)** |

> 完整演进对比与验收归档见 [WAVE5_VERIFICATION_REPORT.md](outputs/wave5-sch2pcb-showcase/WAVE5_VERIFICATION_REPORT.md)、[WAVE6_VERIFICATION_REPORT.md](outputs/wave6-boardc-244-perfect/WAVE6_VERIFICATION_REPORT.md) 与 [WAVE7_VERIFICATION_REPORT.md](outputs/wave7-dfm-emc-showcase/WAVE7_VERIFICATION_REPORT.md)。

### 5. 四大官方验收案例（`benchmarks/run_acceptance.py`）
- `case1_imu_coopt`：**PASS**（61 器件 4 层 IMU 板，综合分 `0.00 → 58.95`，0 底层器件，0 验证错误）
- `case2_hwpack_roundtrip`：**PASS**（CircuitPack 反编译 2 包 → 3 次安装 → 协同优化 → 回写校验 → 导出 4 包 + HTML 选型器）
- `case3_congestion_recovery`：**PASS**（禁布区冲突 `2 → 0`，综合分 `62.36 → 99.21`，0 验证错误）
- `case4_spi_plugin_benchmark`：**PASS**（3 组 SPI 插件同场评测，`builtin-mvp` 得分 `99.55` 胜出，0 验证错误）

---

## 四、快速上手

### 1. 环境准备
- **Python**：`3.11+`
- **Rust 工具链**（构建高性能 `coopt-router-rs` 路由内核，零额外在线依赖）：`cargo` `1.75+`
- **嘉立创 EDA 专业版桌面客户端**：推荐 `v4.1.126+`（半离线/离线模式，确保 `lceda-pro` 可被检测到）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install -e ./nextgen_engine

# 编译 Rust 路由内核（离线零警告）
cargo build --manifest-path nextgen_engine/rust/coopt-router-rs/Cargo.toml --release --offline
```

### 2. 常用 CLI 命令（`cpco`）

```bash
# === 1. 底座解析、纯原理图新建空白 PCB、格式校验与原生 DRC（含 G6 无头模式） ===
cpco doctor
cpco import-epro2 path/to/project.epro2 --out-dir ./workspace_projects
cpco sch-to-pcb benchmarks/boards/BoardC_IMU_4L --out-dir ./work_temp/blank_4l --layers 4 --board-size 50,36 --json
cpco inspect benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --json
cpco validate benchmarks/boards/BoardC_IMU_4L/pcb/PCB1.epcb2 --lenient
cpco drc benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3 --headless --json

# === 2. 双向标准化硬件包 (.hwpack) 与自然语言约束编译 ===
cpco decompile benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --out-dir ./hwpacks --mode rigid
cpco pack-selector benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --out ./selector.html
cpco pack-export benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --out-dir ./release_bundle --select-file ./selection.json
cpco pack-install path/to/Target.eprj3 ./hwpacks/power-ldo-tps7a2033pdbvr-u2.hwpack --mode rigid --net-map 3V3_SENS=3V3_AUX
cpco compile-constraints benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 \
  --text "单面贴片，背面禁放；USB1 锁定在板底边；3V3_SENS 去耦电容距离不超过 2.0mm" \
  --out ./cpco_constraints.json

# === 3. 2/4 层摆布双向协同（0-Token / rule / 云端 api + 原生重铺 + 原生 DRC 二轮闭环） ===
cpco coopt benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 \
  --agent-mode off --repour auto --time-budget 180 --out-dir ./outputs/demo_boardc --validate

# 开启三段式 Agent 闭环与 G6 原生 PCB_Drc 二轮修复（支持泪滴 / 空洞补地孔 / 晶振包地可开关选项）
cpco coopt benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3 \
  --agent-mode rule --native-drc --teardrops --stitch-vias --crystal-guard --out-dir ./outputs/demo_boardb_drc --validate

# 通过宿主 Harness 协议接入 Antigravity (Gemini) / Codex (GPT)，无需原生 API Key
cpco coopt benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 \
  --agent-mode harness --agent-harness-dir ./work_temp/harness_c --time-budget 90 --validate

# === 4. 开放 Engine SPI 热插拔（含 G6 FreeRouting DSN/SES 扩展后端） ===
# 挂载内置 Python / JSON CLI 示例插件
cpco coopt benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3 \
  --placement-engine plugins_examples.python_spread_placer:SpreadPlacementEngine \
  --routing-engine "cmd:python plugins_examples/cli_json_router.py --input {input} --output {output}" \
  --iterations 3 --out-dir ./outputs/coopt_custom --validate

# 挂载 G6 FreeRouting SPI 后端（需配置 CPCO_FREEROUTING_EXE 或 PATH 中的 freerouting-cli）
cpco coopt benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3 \
  --placement-engine identity --routing-engine freerouting \
  --iterations 1 --out-dir ./outputs/coopt_freerouting --validate

# === 5. 官方验收套件、L0–L7 阶梯验收、外部对照与回归测试 ===
python benchmarks/run_acceptance.py --out-dir ./work_temp/acceptance_run
python benchmarks/run_ladder_acceptance.py --levels 0,1,2,3,4,5,6,7 --out-dir ./work_temp/ladder_run
python benchmarks/run_external_comparison.py --out ./work_temp/external_run
python benchmarks/run_agent_closed_loop_benchmark.py --modes off,rule --out-dir ./work_temp/agent_bench

# 全量自动化回归测试（Rust 175 项 & Python 540+ 项）
cargo test --manifest-path nextgen_engine/rust/coopt-router-rs/Cargo.toml --offline
pytest -q -p no:cacheprovider
```

> **多模型配置说明**：默认 `off`（0-Token 纯引擎）和 `rule`（离线确定性三段闭环）无需 API Key；如需对接外部 OpenAI 兼容云端大模型（DeepSeek / Qwen / GLM / Kimi / 豆包 / MiniMax / OpenAI / 本地 Ollama），设置环境变量 `CPCO_LLM_PROVIDER`、`CPCO_LLM_MODEL`、`CPCO_LLM_API_KEY`（Ollama 可留空）及可选 `CPCO_LLM_BASE_URL`（留空自动回退厂商默认端点）。

---

## 五、开放引擎插件接口（Engine SPI）与文档导航

第三方引擎可通过 **Python 类继承**（`module.path:ClassName`）或 **跨语言子进程 JSON 协议**（`cmd:<command>`）零侵入接入调度器与 `cpco benchmark`：

- 架构与协议规范：[docs/architecture.md](docs/architecture.md) · [nextgen_engine/PROTOCOL_V2.md](nextgen_engine/PROTOCOL_V2.md)
- 插件开发指南（含 FreeRouting SPI）：[plugins_examples/README.md](plugins_examples/README.md)
- 基准与阶梯验收说明：[benchmarks/README.md](benchmarks/README.md)

---

## 六、开源许可证

本项目基于 [Apache-2.0 License](LICENSE) 开源。  
`#嘉立创EDA AI生态热身赛`
