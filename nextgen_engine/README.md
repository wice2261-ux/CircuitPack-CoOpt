# CoOpt-v2 · 下一代双核跨学科 PCB 摆布协同引擎

> 独立研发的下一代 **Python 离散规划大脑（`OR-Tools CP-SAT` + `Shapely`）+ Rust 精确几何布线加速核（`coopt-router-rs` + `rstar`）** 双核引擎，面向嘉立创 EDA 专业版（`.eprj3` / `.epcb2`），严守原原理图引脚连接不变（`preserve_schematic_pins = true`）。
>
> - 完整协议与架构规范：[PROTOCOL_V2.md](PROTOCOL_V2.md)
> - 主干 `src/cpco/` 迁移指南：[TRUNK_MIGRATION_GUIDE.md](TRUNK_MIGRATION_GUIDE.md)

---

## 一、核心架构：五段式跨学科协同流水线

1. **Protocol v2 精确几何底座与独立审计器**：解析 `.epcb2` 真实多边形（含圆角矩形、凹板框、槽孔、禁布区与灌铜区 `geometry_regions[]`）、类型化端点 `endpoint_refs`（消除多通道 ESD / 多电源脚歧义）、三档冲突证据 `witnesses[]` 与能力协商 `describe()`；独立 `AuditReportV2` 基于 `Shapely STRtree` 执行法学三层词典序审计（**Tier 0 宪法硬红线 > Tier 1 基本法强约束 > Tier 2 习惯法软目标**）与端点级物理铜连通性验证。
2. **Pass 0 + Pass 1 · 城市规划分区 + 街廓通道图 + 端口逆序数 + 图着色**：构建真实 mm 截面容量分层通道图（差分按 $2w+g+2c$ 占宽，共享 SPI 总线共用树干只计一次），以 `O(p log p)` 端口投影逆序数与通道容量双诊断分流“优先旋转 vs 移块/换层”，并以编译器图着色预分配 2/4 层首选层。
3. **Pass 2 · 退界光环 + `OR-Tools CP-SAT` 联合离散摆放 + TeX 盒胶水对齐**：在 CP-SAT 中严格编码零重叠（`AddNoOverlap2D`）、多边形禁布/圆角板框、`rigid` 复合刚体旋转、两轮同一 `witness` 触发 `±2 mm` 边缘阻容解锁与 **Benders `CAPACITY_CUT_PROOF` 布尔排除子句**；支持 `optimize`（增量/局部窗口联合重摆）与 `fresh`（打乱从零铺开）双模式，末步执行 TeX 盒-胶水基线视觉对齐。
4. **Pass 3 · Rust 高性能精确净距布线核（`coopt-router-rs`）**：基于 `rstar` 2D R-Tree 实现微秒级真实铜皮/焊盘/过孔/禁布区净距检验，覆盖① 焊盘逃逸与去耦直连、② 机器人 **6D 状态空间耦合差分对扫掠**、③ 4 层内电层就近扇出过孔与共享总线多源 Steiner 树、④ 45° 八方向 PathFinder 协商拥塞拆线与橡皮筋/45° 平滑；缺失二进制时，只有通过语义能力检查的小型请求可使用 Python 参考路由。含原生制造规则、槽孔或层操作策略的请求需要 Rust。
5. **Pass 4 · 控制论反事实试探 + 两级极低 Token Agent**：以交通经济学拥堵价 $\lambda_e$ 与科斯拆迁报价驱动局部反事实试探回滚；默认 **0 Token** 运行，仅在停滞或硬死锁时按需触发 **Level 1 停滞候选排序（< 300 Tokens）** 与 **Level 2 法学衡平法庭个案豁免（< 1,000 Tokens，严禁豁免 Tier 0 宪法层）**。

---

## 二、实测验收数据（11 项 Rust + 96 项 Python 测试全过）

### 1. `BoardC_IMU_4L` 扰动纵切片（Rust vs Python 同条件对照）

| 布线内核 | 端到端耗时 | 端点连通 | Tier 0 硬违例 | Tier 1 强违例 | USB 穿通链 / 交叉 | 去耦（几何 / 实际走线） | `lceda-pro` 校验 |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Python 参考核 | 90.155 s | 40/42 | 0 | 3 | Pass / 1 | 9/9 · 9/9 | 0 errors |
| **Rust `coopt-router-rs`** | **12.657 s (7.12×)** | **42/42 (100%)** | **0** | **0** | **Pass / 0** | **9/9 · 9/9** | **0 errors** |

### 2. 三块真实基准板全流程实测（`CP-SAT` + `coopt-router-rs`，独立 `AuditReportV2`）

| 基准板 | 层数 / 器件 | CP-SAT 摆放耗时（打乱 `fresh`） | 整板协同耗时 | 端点连通 | Tier 0 | 过孔 | `lceda-pro` 校验 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BoardA_USB_Power` | 2L / 12 器件 | 515 ms | 6.953 s | **51/51 (100%)** | **0** | 14 | **0 errors** |
| `BoardB_MCU_Base` | 2L / 11 器件 | 625 ms | 8.219 s | **52/52 (100%)** | **0** (T1=0) | 12 | **0 errors** |
| `BoardC_IMU_4L` | 4L / 61 器件 | 1,719 ms | 41.813 s | **226/244 (92.6%，地平面 100%)** | **0** | 144 | **0 errors** |

### 3. 两级极低 Token Agent 同预算消融实验（`coopt-v2 ablate-agent --router rust`）

| 实验场景 | 对照组 | 端点连通 | Tier 0 / Tier 1 | 已验证模块扰动 | 试探次数 | 估算 Token | 实测效果 |
| :--- | :--- | ---: | :---: | ---: | :---: | ---: | :--- |
| **Exp A · L1 意图排序** | `deterministic_order` | 42/42 | 0 / 0 | 1.000 mm | 1/1 | 0 | 扰动了已验证模块 |
| **Exp A · L1 意图排序** | **`agent_level1_rule`** | **42/42** | **0 / 0** | **0.000 mm** | 1/1 | **127** | **零扰动且 100% 连通** |
| **Exp B · L2 衡平死锁** | `deterministic_only` | 0/2 | 0 / 2 | 0.000 mm | 2/3 | 0 | 单面死锁无法布通 |
| **Exp B · L2 衡平死锁** | **`agent_two_tier_equity`** | **2/2** | **0 / 0** | 0.000 mm | 3/3 | **117** | **签发 R1 单件背面豁免恢复 100% 连通** |

---

## 三、快速上手

```powershell
# 1. 安装 Python 规划大脑（预编译 wheel）
.\.venv\Scripts\pip.exe install -e nextgen_engine

# 2. 编译 Rust 精确几何布线加速核（支持 --offline）
cd nextgen_engine/rust/coopt-router-rs
cargo build --release --offline
cargo test --offline

# 3. 常用命令
coopt-v2 inspect-v2 benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3
coopt-v2 audit benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3
coopt-v2 place-benchmark benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --mode fresh --scramble --validate
coopt-v2 slice-benchmark benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3 --perturbed --placer cpsat --router rust --validate
coopt-v2 run benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3 --placer cpsat --router rust --advisor rule --emit-html --out-dir ./out_b --validate
coopt-v2 ablate-agent --router rust --out-dir ./out_ablation
```
