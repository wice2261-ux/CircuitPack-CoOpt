# CircuitPack-CoOpt · 电路包与摆布协同引擎

> 面向 **嘉立创 EDA 专业版（`.eprj3` + `lceda-pro` CLI）** 的双向标准化硬件包生态与可插拔多因素摆布协同优化引擎。  
> 参赛话题：`#嘉立创EDA AI生态热身赛`

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![JLCEDA Pro](https://img.shields.io/badge/JLCEDA_Pro-4.1.118%2B-1D5EFF.svg)](https://lceda.cn/page/download)

---

## 一、项目背景与设计理念

在基于嘉立创 EDA 专业版的硬件研发中，开源工程复用与 PCB 摆布之间长期存在断层：

1. **开源参考难以标准化流转**：现有 AI 工具阅读参考工程后多停留于文字总结，难以把电源、USB、传感器等成熟子电路连同其隐含物理约束（去耦电容距离、差分对穿通顺序、禁布区、刚性紧凑排布）提取为自包含模块；作者在开源发布时也缺少主动打包标准模块的工具。
2. **PCB 摆放与布线割裂**：传统自动布局/布线缺少电路语义与多维约束；纯大模型逐点生成版图则 Token 开销高且几何可靠性不足。

**CircuitPack-CoOpt** 采用 **「AI 语义提取与约束编译 + 确定性可插拔摆布协同求解」** 架构，在不擅自篡改原原理图引脚连接的前提下，以统一 **中间表示（`BoardIR`）** 和 **多维约束契约（`ConstraintContract`）** 贯通模块复用与 2/4 层 PCB 摆布双向协同闭环。

```mermaid
flowchart LR
    A[".epro2 / .eprj3<br/>+ 自然语言约束"] --> B["双向硬件包 (.hwpack)<br/>导入反编译 ↔ 导出主动打包"]
    B --> C["BoardIR +<br/>ConstraintContract"]
    C --> D["CoOpt 协同调度器"]
    D <-->|"PlacementEngine SPI"| E["多因素摆放引擎<br/>(rigid/elastic 宏块)"]
    D <-->|"RoutingEngine SPI"| F["2/4 层分层布线引擎<br/>+ RoutingFeedback"]
    D --> G[".epcb2 无损回写 +<br/>lceda-pro format validate"]
```

---

## 二、核心特性与里程碑路线图

| 里程碑 | 状态 | 核心交付内容 |
| :--- | :---: | :--- |
| **M0 · 底座与协议层** | ✅ 已完成 | `BoardIR`、`ConstraintContract`（6 类约束原语 + `rigid`/`elastic` 模式）、开放 `Engine SPI`（Python + 跨语言 JSON CLI）、`.eprj3` 无损读写器、`lceda-pro` CLI 桥接与 `pytest` 回归套件 |
| **M1 · 双向硬件包 `#4`** | ⏳ 规划中 | 子电路图聚类反编译、自包含 `.hwpack` 装包（位号/ID 无冲突重映射）、导出主动勾选打包与中文模块卡片生成 |
| **M2 · 多因素摆放引擎** | ⏳ 规划中 | `rigid`（默认刚性积木）/`elastic` 宏块摆放、差分极性对齐、去耦贴近、背面禁放/少放与禁布区碰撞硬拦截 |
| **M3 · 摆布双向协同 `#1`** | ⏳ 规划中 | 2/4 层分层布线器、`RoutingFeedback` 拥塞回传驱动器件微移/旋转/刚性边缘柔性降级、单文件交互式 HTML 看板 |
| **M4 · 插件生态与四大案例** | ⏳ 规划中 | 第三方自定义引擎示例插件、原生 `PCB_Drc` 闭环复验、3 块基准板 × 4 个可运行验收测试案例 |
| **M5 · 多模型横向实测** | ⏳ 规划中 | Harness 模式（Codex / Google Antigravity / Trae）与 OpenAI 兼容 API / Ollama 多厂商横向实测报告 |

---

## 三、目标验收表

| 编号 | 级别 | 权重 | 核心目标 | 量化验收标准 |
| :--- | :---: | :---: | :--- | :--- |
| **G1** | P0 核心 | 20% | `.eprj3` 读写底座与 CLI 桥接 | 支持 `.epro2` 导入转 `.eprj3`、完整解析 `.esch2`/`.epcb2` 为 `BoardIR`、回写后通过 `lceda-pro format validate`（0 error） |
| **G2** | P0 核心 | 20% | 双向标准化硬件包与约束契约 | 支持反编译 ≥ 2 类子电路为带约束契约的硬件包、无冲突装包进新工程、自然语言追加约束，且支持导出时主动勾选模块生成开源发布包 |
| **G3** | P0 核心 | 25% | 多因素摆放 + 摆布双向协同默认引擎 | 严守原原理图引脚；满足背面禁放/禁布区/固定件硬约束，量化优化差分对齐、去耦距离与布通率，展示“布线反馈触发重新摆放”的闭环 |
| **G4** | P0 核心 | 15% | 开放引擎插件接口（Engine SPI）与评测基准 | 提供标准化 `PlacementEngine` / `RoutingEngine` 接口（Python SPI + JSON CLI 协议）、插件模板及示例插件 Benchmark 对比报告 |
| **G5** | P0 核心 | 10% | 测试案例与多模型兼容实测 | 仓库含 ≥ 4 个一键可运行测试案例（含正常/异常场景），同一版本实测通过 ≥ 3 家主流大模型厂商并附可复现运行记录 |
| **G6** | P1 进阶 | 10% | 原生 DRC 闭环与外部布线引擎桥接 | 自动汇总嘉立创原生 `PCB_Drc` 违例辅助二轮修复；可选桥接 1 个外部开源布线引擎作为 SPI 扩展后端 |

---

## 四、快速上手（M0 底座验证）

### 1. 环境准备
- **Python**：`3.11+`
- **嘉立创 EDA 专业版桌面客户端**：推荐 `v4.1.118+`（建议使用半离线或离线模式读写本地 `.eprj3` 工程，确保 `lceda-pro` 或 `easyeda-pro` 可被检测到）

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. 常用 CLI 命令（`cpco`）

```bash
# 1. 检测本机嘉立创 EDA 专业版 CLI 状态与运行模式
cpco doctor

# 2. 将开源 .epro2 工程自动导入转换为本地 .eprj3 文件夹工程
cpco import-epro2 path/to/project.epro2 --out-dir ./workspace_projects

# 3. 解析 .eprj3 工程并输出 BoardIR 统计摘要（器件、层数、网络、差分对、禁布区）
cpco inspect path/to/Project/Project.eprj3 --json

# 4. 调用官方 lceda-pro format validate 对 .esch2 / .epcb2 执行格式与引用校验
cpco validate path/to/Project/pcb/PCB1.epcb2 --lenient

# 5. 运行自动化单元测试与 .eprj3 无损往返回归套件
pytest -q
```

---

## 五、开放引擎插件接口（Engine SPI）概览

第三方或后续自制引擎可通过 **Python 类继承** 或 **跨语言子进程 JSON 协议（C++ / Rust / Go / Python）** 接入协同调度器：

- **`PlacementEngine`**：输入 `(BoardIR, ConstraintContract, RoutingFeedback | None)` → 输出 `PlacementPlan`
- **`RoutingEngine`**：输入 `(BoardIR, PlacementPlan, ConstraintContract)` → 输出 `(RoutingResult, RoutingFeedback)`

详见架构与接口规范文档：[docs/architecture.md](docs/architecture.md)。

---

## 六、开源许可证

本项目基于 [Apache-2.0 License](LICENSE) 开源。  
`#嘉立创EDA AI生态热身赛`
