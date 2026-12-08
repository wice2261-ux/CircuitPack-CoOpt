---
name: circuitpack-coopt
description: >
  驱动 CircuitPack-CoOpt（电路包与摆布协同引擎）处理嘉立创 EDA 专业版 .eprj3 / .epro2 工程：
  检测 lceda-pro CLI、导入转换 .epro2、提取 BoardIR、校验 .esch2/.epcb2、管理双向硬件包 (.hwpack) 与约束驱动的 2/4 层 PCB 摆布协同优化。
---

# CircuitPack-CoOpt Skill

当用户需要分析、复用或优化嘉立创 EDA 专业版（`.eprj3` / `.epro2`）工程时使用本 Skill。

## 核心工程准则
1. **严守原理图网表**：任何 PCB 摆放与布线协同优化严禁擅自篡改原理图引脚连接。
2. **写盘必校验**：修改 `.esch2` 或 `.epcb2` 后，必须运行 `cpco validate <file> --lenient`（底层调用 `lceda-pro format validate`）确认零错误。
3. **跨平台与编码**：在 Windows 下通过 `cpco` CLI（Python `subprocess`）与 `lceda-pro` 交互，避免 PowerShell 直接重定向 `lceda-pro` 导致标准输出丢失。

## 常用命令（M0 基线）
```bash
# 检查本机 lceda-pro / easyeda-pro 客户端与运行模式（推荐 HALF_OFFLINE / OFFLINE）
cpco doctor

# 将 .epro2 工程包导入为本地 .eprj3 文件夹工程
cpco import-epro2 <input.epro2> --out-dir <target_dir>

# 提取并查看 .eprj3 工程的 BoardIR 拓扑与几何摘要
cpco inspect <Project.eprj3> --json

# 校验生成的或修改后的 .epcb2 / .esch2 文件
cpco validate <PCB1.epcb2> --lenient
```
