# CircuitPack-CoOpt · 基准工程库与四大官方验收测试案例

本目录提供 **3 块真实嘉立创 EDA 专业版（`.eprj3`）基准工程** 与 **4 个一键可运行自动化验收测试案例**，覆盖 2/4 层电路板、正常协同优化、双向标准化硬件包、异常冲突自恢复与开放引擎插件热插拔跑分。

---

## 一、三块真实基准板（全部经 `lceda-pro format validate --lenient` 0 错误校验）

| 基准板 | 层数 | 器件数 | 核心电路与测试定位 | 校验状态 |
| :--- | :---: | :---: | :--- | :---: |
| **`BoardA_USB_Power`** | 2 层 | 12 | Type-C (`USB1`) + `USBLC6` ESD (`D1`) + `CH340C` USB转串口 (`U9`) + `TPS7A2033` 3.3V LDO (`U2`) + 禁布区 + `USB_DP/DM` 差分对；兼作 2 层基准板与 `.hwpack` 拆包母板 | `.esch2` 0 err / `.epcb2` 0 err |
| **`BoardB_MCU_Base`** | 2 层 | 11 | `STM32G030K8T6` 最小系统（8MHz 晶振、复位按键、SWD 调试口、NTC 温度采集）；作为 `.hwpack` 无冲突装包与开源导出目标底板 | `.esch2` 0 err / `.epcb2` 0 err |
| **`BoardC_IMU_4L`** | 4 层 | 61 | 真实 4 层多传感器 IMU 阵列板（4× `LSM6DSOTR` SPI IMU、`BMP581` 气压计、`MMC5983MA` 磁力计、双路 `3V3_MCU/3V3_SENS` LDO、`CH340C` USB 差分、加热驱动与 `PROHIBIT` 禁布区） | `.esch2` 0 err / `.epcb2` 0 err |

---

## 二、四大一键可运行验收测试案例

```bash
# 一键运行全部 4 个官方验收测试案例（自动调用 lceda-pro format validate 复验）
python benchmarks/run_acceptance.py --out-dir work_temp/acceptance_run

# 如需仅跑指定案例或输出 JSON 报告
python benchmarks/run_acceptance.py --cases 1,2,3,4 --out-dir work_temp/acceptance_run --json
```

| 案例 | 脚本 | 对应验收目标 | 核心验证内容 |
| :--- | :--- | :---: | :--- |
| **Case 1** | `benchmarks/cases/case1_imu_coopt.py` | G1 + G3 | 在 61 器件 4 层 `BoardC_IMU_4L` 上编译中文自然语言约束（单面贴片、底边锁定、去耦 ≤2mm、USB 差分穿通顺序），运行 3 轮摆布协同，验证 100% 保留原理图引脚、综合分显著提升、`report.html` 生成及 `.epcb2` 零错误校验 |
| **Case 2** | `benchmarks/cases/case2_hwpack_roundtrip.py` | G2 | 从 `BoardA_USB_Power` 反编译 USB 与电源 `.hwpack`（`slice.esch2` 0 错误），依次以 `rigid`、`rigid` 与第二次 `elastic + --net-map 3V3_SENS=3V3_AUX` 装入 `BoardB_MCU_Base`（验证位号重排、SCH↔PCB `Unique ID` 同步与包内私有网络隔离防短路），协同后按勾选清单主动导出开源发布包 |
| **Case 3** | `benchmarks/cases/case3_congestion_recovery.py` | G3 + G5（异常/恢复） | 在 `BoardA_USB_Power` 注入异常禁布区占位与拥塞冲突，并测试非法器件位号 `ZZ99` 的自然语言容错告警；验证 `Iter 0` 如实检出违例、`RoutingFeedback` 驱动器件让道脱困（禁布违例降至 `0`、得分大幅提升）且写盘 0 错误 |
| **Case 4** | `benchmarks/cases/case4_spi_plugin_benchmark.py` | G4 | 在 `BoardA_USB_Power` 运行 `cpco benchmark` 横向对比 3 组引擎（`identity-baseline`、`builtin-mvp`、第三方 Python `SpreadPlacementEngine` + 跨语言 JSON CLI `cli_json_router.py`），输出 `benchmark_results.json`、`BENCHMARK_SUMMARY.md` 与 `benchmark.html`，全部写盘 0 错误 |
