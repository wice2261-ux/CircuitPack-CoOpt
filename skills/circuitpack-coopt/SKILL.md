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

## 常用命令（M0 – M4 全流程基线）
```bash
# === M0 · 检测、导入与校验 ===
# 检查本机 lceda-pro / easyeda-pro 客户端与运行模式（推荐 HALF_OFFLINE / OFFLINE）
cpco doctor

# 将 .epro2 工程包导入为本地 .eprj3 文件夹工程
cpco import-epro2 <input.epro2> --out-dir <target_dir>

# 提取并查看 .eprj3 工程的 BoardIR 拓扑与几何摘要
cpco inspect <Project.eprj3> --json

# 校验生成的或修改后的 .epcb2 / .esch2 文件
cpco validate <PCB1.epcb2> --lenient

# === M1 · 双向硬件包 (.hwpack) 与约束编译 ===
# 预览自动发现的子电路模块列表（不落盘）
cpco decompile <Project.eprj3> --out-dir ./hwpacks --list-only --json

# 反编译子电路为自包含 .hwpack（默认 rigid 刚性积木，可选 --mode elastic）
cpco decompile <Project.eprj3> --out-dir ./hwpacks --mode rigid

# 生成单文件交互式 HTML 开源模块导出勾选器
cpco pack-selector <Project.eprj3> --out ./selector.html

# 按勾选清单或指定模块导出开源发布包（原工程 + hwpacks/ + 索引目录 + selector.html）
cpco pack-export <Project.eprj3> --out-dir ./release_bundle --select-file ./selection.json

# 无冲突安装 .hwpack 到目标工程（同步更新 .esch2/.epcb2 与 cpco_constraints.json）
cpco pack-install <Target.eprj3> ./hwpacks/<pack>.hwpack --mode rigid --net-map OLD=NEW

# 自然语言编译约束契约（默认 rule 离线解析；配置 CPCO_LLM_* 时可走 api 模式）
cpco compile-constraints <Project.eprj3> --text "单面贴片，背面禁放；USB1 锁定在板底边" --out ./cpco_constraints.json

# === M2 + M3 · 摆布双向协同闭环与引擎热插拔 ===
# 运行默认可插拔基线引擎（生成优化版 .epcb2 副本、coopt_history.json 与交互式 report.html 并做官方校验）
cpco coopt <Project.eprj3> --iterations 3 --out-dir ./coopt_out --validate

# 挂接自定义或第三方引擎（Python module:Class 或跨语言 cmd:...）
cpco coopt <Project.eprj3> --placement-engine <pkg.mod:Class> --routing-engine "cmd:<command>" --out-dir ./coopt_out --validate

# === M4 · 引擎横向评测、DRC 复验与四大官方验收 ===
# 同板同约束横向对比多组 Engine SPI 引擎并生成 benchmark.html
cpco benchmark <Project.eprj3> --candidate "builtin-mvp|builtin|builtin" --candidate "custom|pkg:Placer|cmd:python router.py" --out-dir ./bench_out --validate

# 运行原生 PCB_Drc（桌面已连接时）或离线格式校验 + 几何预检
cpco drc <Project.eprj3> --json

# 一键执行全部 4 个官方验收测试案例
python benchmarks/run_acceptance.py --out-dir ./work_temp/acceptance_run
```

## Agent Harness 零 API 协作流程（Codex / Antigravity / Trae）
当在付费订阅 Agent 宿主内运行且未配置外部 API Key 时：
1. 先调用 `cpco compile-constraints <Project.eprj3> --text "<用户自然语言>" --emit-prompt` 获取紧凑的 `BoardIR` 摘要与 `ConstraintContract` Schema；
2. 由宿主大模型直接生成符合 Schema 的约束补丁 JSON 文件 `patch.json`；
3. 调用 `cpco compile-constraints <Project.eprj3> --apply-json patch.json --out cpco_constraints.json` 完成 `BoardIR` 合法性校验与合入。
