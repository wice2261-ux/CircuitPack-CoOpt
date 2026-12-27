# CircuitPack-CoOpt · 开放引擎插件开发指南（Engine SPI）

`CircuitPack-CoOpt` 将 **`.eprj3` 读写 / `BoardIR` / `ConstraintContract` / 双向协同调度 / 量化评测 / HTML 看板** 与 **具体摆放/布线算法引擎** 完全解耦。任何开发者或团队（以及后续的满血摆布协同引擎）都可以通过以下两种开放协议零侵入热插拔替换默认引擎，并直接在 `cpco benchmark` 中同场跑分对比。

---

## 一、方式 A：Python 原生插件（`module.path:ClassName`）

参考示例：[python_spread_placer.py](python_spread_placer.py)（`SpreadPlacementEngine`）。

1. 继承 `cpco.spi.PlacementEngine`（或 `cpco.spi.RoutingEngine`）；
2. 实现 `place(self, request: PlacementRequest) -> PlacementPlan`（或 `route(self, request: RoutingRequest) -> RoutingOutput`）；
3. 严守约定：**绝不篡改原理图引脚网络**，所有几何坐标与尺寸统一为毫米（`mm`）。

```bash
# 直接挂载运行摆布协同
cpco coopt benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3 \
  --placement-engine plugins_examples.python_spread_placer:SpreadPlacementEngine \
  --routing-engine builtin \
  --iterations 3 --out-dir ./out_custom --validate
```

---

## 二、方式 B：跨语言子进程 JSON CLI 协议（`cmd:<command>`）

参考示例：[cli_json_router.py](cli_json_router.py)（纯标准库，**零 `cpco` 依赖**，等价于任意 C++ / Rust / Go / Node / Python 独立可执行程序）。

支持两种 I/O 模式：
- **标准输入/输出（stdin/stdout）**：从 `stdin` 读取 UTF-8 JSON（`PlacementRequest` / `RoutingRequest`），向 `stdout` 输出 JSON（`PlacementPlan` / `RoutingOutput`）；
- **文件占位符模式**：命令中带 `{input}` / `{output}` 时，`cpco` 自动写入临时输入文件并读取输出文件。

```bash
# 挂接跨语言 JSON CLI 布线引擎 + Python 摆放插件
cpco coopt benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3 \
  --placement-engine plugins_examples.python_spread_placer:SpreadPlacementEngine \
  --routing-engine "cmd:python plugins_examples/cli_json_router.py --input {input} --output {output}" \
  --iterations 3 --out-dir ./out_cli_plugin --validate
```

---

## 三、统一 Benchmark 横向评测与替换满血引擎

使用 `cpco benchmark` 可在同一块工程、同一份 `ConstraintContract` 下并行评测多组引擎组合，自动输出排行榜 `BENCHMARK_SUMMARY.md`、`benchmark_results.json` 与交互式单文件看板 `benchmark.html`：

```bash
cpco benchmark benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3 \
  --candidate "identity-baseline|identity|builtin" \
  --candidate "builtin-mvp|builtin|builtin" \
  --candidate "custom-spi|plugins_examples.python_spread_placer:SpreadPlacementEngine|cmd:python plugins_examples/cli_json_router.py --input {input} --output {output}" \
  --iterations 3 --out-dir ./bench_out --validate
```

后续接入满血摆放/布线求解引擎时，只需按上述协议指定 `--placement-engine` / `--routing-engine`（或替换 `builtin` 默认指向），无需改动协同调度器、`.eprj3` 读写器、验收案例或可视化看板。

## 四、FreeRouting 布线插件（Specctra DSN / SES）

[FreeRoutingSPIEngine](freerouting_spi_router.py) 需要可执行的 `lceda-pro`、FreeRouting CLI 和包含 PCB 的文件夹工程（`.eprj3`）。插件在临时副本中应用摆放方案、清理未锁定的布线、导出 DSN，再导入 FreeRouting 生成的 SES，按需重建铺铜。它从保存后的 PCB 读取走线和过孔，并用铜连接性审计生成未布通网络列表。临时工程、DSN、SES 和日志随本次调用清理。

在已安装本项目的 PowerShell 环境中运行。把两个路径替换为实际位置。Python 构造参数 `freerouting_exe` 优先，其次是环境变量。两者均未设置时依次从 `PATH` 查找 `freerouting-cli` 和 `freerouting`。

```powershell
$env:CPCO_FREEROUTING_EXE = (Resolve-Path './tools/freerouting-cli.exe').Path
$project = (Resolve-Path './project/design.eprj3').Path

# 使用完整 Python SPI 名称
cpco coopt $project --placement-engine identity --routing-engine plugins_examples.freerouting_spi_router:FreeRoutingSPIEngine --iterations 1 --out-dir ./out_free --validate

# 固定摆放，使用别名 freerouting 与 builtin 对比
cpco benchmark $project --candidate 'builtin|identity|builtin' --candidate 'freerouting|identity|freerouting' --iterations 1 --out-dir ./bench_free --validate

# JSON 文件接口，输入 RoutingRequest，输出 RoutingOutput
python -m plugins_examples.freerouting_spi_router --input request.json --output result.json
```

也可以把 `--routing-engine` 设为 `"cmd:python -m plugins_examples.freerouting_spi_router --input {input} --output {output}"`。通用子进程接口默认超时为 60 秒，较大工程建议直接使用 Python 插件（默认 `max_passes=50`、`timeout_s=180`）。Windows 上请串行执行各命令，全部完成后运行 `lceda-pro stop`。验收时请分别查看格式校验错误数、未布通网络和原生 DRC 结果。
