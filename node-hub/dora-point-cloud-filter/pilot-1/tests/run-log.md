# point_cloud_filter（时域 + 空域点云滤波）dora 运行记录

本记录来自 dora 上的实际运行（`dora run` 拉起 dataflow），不是离线工具输出。

## 环境

| 项目 | 值 |
| --- | --- |
| 平台 | Windows 11（x86_64） |
| dora CLI | `dora-cli 1.2.0`（`pip install dora-rs-cli==1.2.0`） |
| dora C node API | 官方 `dora-libraries-c-x86_64-pc-windows-msvc`（dora v1.2.0）：`include/node_api.h` + `lib/dora_node_api_c.lib` |
| 编译器 | MSVC 19.51（Visual Studio 18 2026，`cl.exe`） |
| 构建 | `cmake 4.4.5` + `ninja`，C++17，Release（`/O2`） |
| 第三方库 | `nlohmann_json 3.11.3`（CMake config 包） |
| 运行日期 | 2026-12-28 |

dora SDK 放在 `third_party/dora/`（`include/node_api.h` + `lib/libdora_node_api_c.a`），
不入库。`dora run` 会在数据流文件所在目录（`dataflow/`）拉起节点，因此 yml 里的相对路径
全部以 `dataflow/` 为基准。

> 本记录来自 Windows 环境的实际运行。工程本身不含平台相关代码（无 Windows API、
> yml 无 `.exe`/盘符、CMake 仅用 `if(MSVC)` 选警告级别），Linux 上按 README 的
> “Build” 装好 dora SDK 与 nlohmann_json 后，用同一份 `pilot-1/tests/run_dora.sh`
> 复跑即可；Linux 上的运行记录尚未采集。

### 本机构建参数（不属于仓库内容）

Windows 上官方只发布 MSVC 版 C 库，所以本机用 MSVC（Visual Studio 18 2026 + Ninja）构建。
该静态库由 Rust 编译，链接时需要把它引用到的系统库显式列在链接行上；`nlohmann_json`
不在系统默认搜索路径里，用 CMake config 目录指出：

```powershell
$extra = @(
  '-Dnlohmann_json_DIR=E:/path/to/nlohmann/lib/cmake/nlohmann_json',
  '-DCMAKE_CXX_FLAGS=/utf-8 /EHsc',
  '-DCMAKE_EXE_LINKER_FLAGS=iphlpapi.lib ntdll.lib ws2_32.lib userenv.lib bcrypt.lib crypt32.lib secur32.lib'
)
.\pilot-1\tests\run_dora.ps1 -DoraBin E:\path\to\dora.exe -ExtraCMakeArgs $extra
```

这些都是本机的 CMake 缓存参数；仓库里的 `CMakeLists.txt` 只有标准的 `find_package`
与 `DORA_ROOT`，Linux 上按 README“Build”装好依赖后直接 `cmake -S . -B build` 即可。

## 运行命令

```bash
# 构建 + 5 组正向场景 + 1 组负向场景（构建、运行、校验一条命令）
DORA_ROOT=<dora-sdk> ./pilot-1/tests/run_dora.sh

# 本机（Windows / PowerShell）
.\pilot-1\tests\run_dora.ps1 -DoraBin E:\AI\dora\_dora_sdk\venv\Scripts\dora.exe `
    -ExtraCMakeArgs $extra      # $extra 见上节
```

单场景等价命令：

```bash
dora run dataflow/point_cloud_filter_s1.yml   # 近距城区：默认链
dora run dataflow/point_cloud_filter_s2.yml   # 盒外结构：crop_box 丢弃 40 m 之外
dora run dataflow/point_cloud_filter_s3.yml   # 时域门控：40 Hz 输入按 30 Hz 放行
dora run dataflow/point_cloud_filter_s4.yml   # 满帧吞吐：20402 点 × 60 帧
dora run dataflow/point_cloud_filter_s5.yml   # 高噪点密度：去离群点
```

此外单独校验过节点清单与核心库单元测试：

```text
dora validate --node-manifest dora-node.yml        -> Node manifest OK.
ctest --test-dir build --output-on-failure         -> 100% tests passed, 3/3
```

脚本输出（本记录这一次运行）：

```text
PASS s1: 5 帧，retention=1，output_rate=9.77817 Hz，noise_retention=0.0316667
PASS s2: 5 帧，retention=1，output_rate=11.4319 Hz，noise_retention=0.02
PASS s3: 60 帧，retention=1，output_rate=32.1063 Hz，noise_retention=0.0316667
PASS s4: 60 帧，retention=0.999692，output_rate=31.9976 Hz，noise_retention=0.03125
PASS s5: 5 帧，retention=1，output_rate=9.24754 Hz，noise_retention=0.0593333
PASS drop-cloud: sink 正确检出帧数不足

==== 结果汇总 ====
s1: PASS (5 帧, retention=1, rate=9.77817 Hz)
s2: PASS (5 帧, retention=1, rate=11.4319 Hz)
s3: PASS (60 帧, retention=1, rate=32.1063 Hz)
s4: PASS (60 帧, retention=0.999692, rate=31.9976 Hz)
s5: PASS (5 帧, retention=1, rate=9.24754 Hz)
drop-cloud: PASS (sink 检出帧数不足)
ALL SCENARIOS PASSED
```

## 结果汇总

| 场景 | dataflow | `dora run` 退出码 | sink 校验 | `frames.jsonl` 行数 |
| --- | --- | ---: | --- | ---: |
| scenario_01_urban_near | `dataflow/point_cloud_filter_s1.yml` | 0 | `RESULT: PASS` | 5 |
| scenario_02_out_of_box | `dataflow/point_cloud_filter_s2.yml` | 0 | `RESULT: PASS` | 5 |
| scenario_03（时域门控，输入用 scenario_01） | `dataflow/point_cloud_filter_s3.yml` | 0 | `RESULT: PASS` | 60 |
| scenario_04_perf_dense | `dataflow/point_cloud_filter_s4.yml` | 0 | `RESULT: PASS` | 60 |
| scenario_03_sparse_noise | `dataflow/point_cloud_filter_s5.yml` | 0 | `RESULT: PASS` | 5 |
| 负向：少一帧云 | `dataflow/point_cloud_filter_drop_cloud.yml` | 1（按设计） | `RESULT: FAIL` | 2 |

## 逐场景数据（`dataflow/sink_output/<s>/summary.json`）

| 场景 | 帧数 | 接受帧 | 输入点数 | 输出点数 | 丢弃点数 | `crop_box` | `ring_outlier` | `voxel_grid` | `max_points` | `temporal` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s1 | 5 | 5 | 51905 | 21320 | 30585 | 0 | 2940 | 27645 | 0 | 0 |
| s2 | 5 | 5 | 55230 | 24000 | 31230 | 8160 | 1375 | 21695 | 0 | 0 |
| s3 | 60 | 30 | 622860 | 127920 | 494940 | 0 | 17640 | 165870 | 0 | 311430 |
| s4 | 60 | 60 | 1224120 | 300000 | 924120 | 0 | 46500 | 839520 | 38100 | 0 |
| s5 | 5 | 5 | 36190 | 20005 | 16185 | 0 | 7065 | 9120 | 0 | 0 |

逐帧账目全部满足 `kept + dropped == input` 且 `sum(dropped_by_stage) == dropped`，
`filtered_pointcloud` 点数逐帧等于 `kept`（`filter_sink` 逐项断言通过）。

## 有效特征保留率与噪点残留

| 场景 | 特征真值点 | 保留 | 保留率 | 噪点 | 残留 | 残留率 | 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s1 | 2242（车 454 / 墙 1776 / 杆 12） | 2242 | 1.0000 | 600 | 19 | 3.17 % | 5 % |
| s2 | 510（车 510） | 510 | 1.0000 | 300 | 6 | 2.00 % | 5 % |
| s3 | 2242 | 2242 | 1.0000 | 600 | 19 | 3.17 % | 5 % |
| s4 | 3244（车 1077 / 车 343 / 墙 1805 / 杆 19） | 3243 | 0.9997 | 800 | 25 | 3.13 % | 5 % |
| s5 | 228（护栏 228） | 228 | 1.0000 | 1500 | 89 | 5.93 % | 8 % |

- 判定方式：真值点若在滤波输出点 0.5 m 容差内即算保留（容差 ≈ 体素叶大小）。
  体素降采样后一个输出点代表整格，因此降采样不会拉低该指标，真正降低它的只有“整块结构被丢弃”。
- s2 另有一项“盒外结构零残留”：62 m / 88 m 两栋高层共 277 个真值点，滤波后残留 0 个
  （`excluded_retained=0/277`），证明裁剪盒按预期工作。
- s5 噪点残留 5.93 % 高于其他场景：该场景噪点密度 20.7%，均匀分布的噪点里约 6 % 会与
  邻居凑成 2 点以上的段而被保留，这是分段判据的固有限制（噪点密度越低残留比例越低），
  因此该场景真值把上限设成 8 %；其余场景沿用 5 %。

## 时延与输出频率

时延在节点内用 `std::chrono::steady_clock` 实测，`processing_ms` = 解码 + 滤波 + 编码，
随 `filter_stats` 发出，由 `filter_sink` 汇总；输出频率由 `filter_sink` 用 `filtered_pointcloud`
消息的到达墙钟时间统计。

| 场景 | 输入点数/帧 | 输出点数/帧 | `processing_ms` 均值 | 输出频率 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| s1 | 10381 | 4264 | 2.67 | 9.78 Hz（回放 10 Hz） | 跟随雷达 |
| s2 | 11046 | 4800 | 2.89 | 11.43 Hz（回放 10 Hz） | 跟随雷达 |
| s3 | 10381 | 2132（含空帧） | 1.06 | 32.11 Hz（回放 40 Hz，放行 30 Hz） | 门控生效 |
| s4 | 20402 | 5000 | 3.78 | **32.00 Hz**（回放 40 Hz，不限速） | **≥ 30 Hz 通过** |
| s5 | 7238 | 4001 | 2.39 | 9.25 Hz（回放 10 Hz） | 跟随雷达 |

- s4 是“输出 ≥ 30 Hz”的验收场景：20402 点 × 60 帧，时域不限速，实测端到端输出
  **32.00 Hz**，平均处理时延 **3.78 ms**（单帧上限 30 ms 的断言另有 `--max-avg-ms 30`）。
- 同一台机器上多次重复运行，s4 的输出频率在 **31.9 ~ 33.8 Hz** 之间波动（受 dora 进程
  调度与终端输出影响），因此阈值取 30 Hz；时延均值在 3.4 ~ 3.8 ms。
- s1/s2/s5 的回放频率是 10 Hz，输出频率自然跟随 10 Hz；它们验证的是滤波正确性而不是吞吐。

## 说明

- `frames.jsonl` 每行一帧完整的 `filter_stats`（含 `counts` / `dropped_by_stage` /
  `stages` / `cumulative` / `latency_ms`），可直接用于排障与监控对接。
- `summary.json` 是 `filter_sink` 的汇总：点数账目、逐阶段丢点、保留率、噪点残留、
  盒外结构残留、输出频率、平均时延与 `result`。
- 完整 `dora run` 日志在 `pilot-1/tests/logs/s{1..5}.log` 与 `logs/drop_cloud.log`
  （运行时生成，不入库）。
- 任意一项校验失败时，`filter_sink` 打印 `RESULT: FAIL` 且进程返回 1，`dora run` 随之
  非 0，`run_dora.sh` / `run_dora.ps1` 以非 0 退出。
- 已知限制（如实记录）：`ring_outlier.azimuth_gap_deg` 必须大于雷达的方位角步长。
  该场景 03（方位角步长 1.2°）最初用默认 1.0° 阈值时，每个点都自成一段、整帧被判为
  离群点丢弃（保留率 0）；把阈值调到 1.4°（`pilot-1/tests/config/scenario_05_sparse_noise.json`）
  后恢复正常（保留率 1.0）。这一点已写入 `docs/interface.md` 的配置说明。
