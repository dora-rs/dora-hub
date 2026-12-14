# euclidean_cluster dora 运行记录

本记录来自 dora 上的实际运行，不是离线工具输出。

## 环境

| 项目 | 值 |
| --- | --- |
| 平台 | Windows 11（x86_64） |
| dora CLI | `dora-cli 1.2.0`（`pip install dora-rs-cli==1.2.0`） |
| dora C node API | 官方 `dora-libraries-c-x86_64-pc-windows-msvc`（dora v1.2.0）：`include/node_api.h` + `lib/dora_node_api_c.lib` |
| 编译器 | MSYS2 UCRT64 `g++ 16.2.0` |
| 构建 | `cmake 4.4.5` + `ninja 1.13.2`，C++17，Release |
| 第三方库 | `nlohmann_json 3.11.3`（单头文件） |
| 运行日期 | 2026-12-14 |

dora SDK 放在 `third_party/dora/`（`include/node_api.h` + `lib/libdora_node_api_c.a`），
不入库。`dora run` 会在数据流文件所在目录（`dataflow/`）拉起节点，因此 yml 里的相对路径
全部以 `dataflow/` 为基准。

> 本记录来自 Windows 环境的实际运行。工程本身不含平台相关代码（无 Windows API、
> yml 无 `.exe`/盘符、CMake 仅用 `if(MSVC)` 选警告级别），Linux 上按 README 的
> “Build”一节装好 dora SDK 与 nlohmann_json 后，用同一份 `tests/run_dora.sh`
> 复跑即可；Linux 上的运行记录尚未采集。
>
> 记录产生时节点位于外层工程（`apps/` + `pilot-1/tests/` 布局），日志里的
> `dora run` 命令行仍是旧布局的路径。节点代码、配置、场景数据与期望值未变，
> 迁入 `node-hub/dora-euclidean-cluster/` 后只改了 dataflow 与脚本里的相对路径；
> 在本仓库内的复跑记录待补（本机当前缺少 nlohmann_json，`cmake` 配置阶段即退出，
> 未做二次构建）。

### Windows / MinGW 上的链接差异（本机限制，如实记录）

官方只发布了 **Windows MSVC** 版 C 库，没有 MinGW（GNU）资产。本机没有 MSVC 工具链，
因此用 MSYS2 `g++` 链接该 `.lib`，官方库缺 4 个 MSVC 运行时符号，需在链接时补 4 个本地
兼容符号（`__chkstk`、`__security_cookie`、`__security_check_cookie`、`__GSHandlerCheck`）
以及 `.lib` 内 `.drectve` 引用到的系统库：

```powershell
$shim = "<local>/shim_cpp.o <local>/shim_asm.o"
$syslibs = "-liphlpapi -lntdll -ladvapi32 -luserenv -lws2_32 -lbcrypt -lncrypt -lschannel " +
           "-lcfgmgr32 -lcredui -lcrypt32 -lcryptnet -lfwpuclnt -lmsimg32 -lmswsock " +
           "-lopengl32 -lsecur32 -lsynchronization"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
      "-DCMAKE_PREFIX_PATH=<local>/nlohmann" `
      "-DCMAKE_EXE_LINKER_FLAGS=$shim" "-DCMAKE_CXX_STANDARD_LIBRARIES=$syslibs"
cmake --build build
```

这个 shim 只用于本机验证，未纳入仓库：Linux 上直接用官方 `libdora_node_api_c.a`、
Windows + MSVC 上直接用官方 `.lib`，都不需要它。除链接参数外，仓库里的代码、CMake 与
dataflow 未做 Windows 专用改动。

## 运行命令

```bash
# 构建 + 3 组场景（构建、运行、校验一条命令）
DORA_ROOT=<dora-sdk> ./tests/run_dora.sh

# 本机（Windows / PowerShell）
.\tests\run_dora.ps1 -DoraRoot E:\AI\dora\dora_nav_euclidean_cluster\third_party\dora `
                             -DoraBin E:\AI\dora\_dora_sdk\venv\Scripts\dora.exe
```

单场景等价命令：

```bash
dora run dataflow/euclidean_cluster_s1.yml
dora run dataflow/euclidean_cluster_s2.yml
dora run dataflow/euclidean_cluster_s3.yml
```

## 结果汇总

| 场景 | dataflow | `dora run` 退出码 | sink 校验 | `objects.jsonl` 行数 |
| --- | --- | ---: | --- | ---: |
| scenario_01_single_near | `dataflow/euclidean_cluster_s1.yml` | 0 | `RESULT: PASS` | 3 |
| scenario_02_multi_range | `dataflow/euclidean_cluster_s2.yml` | 0 | `RESULT: PASS` | 3 |
| scenario_03_sparse_and_filter | `dataflow/euclidean_cluster_s3.yml` | 0 | `RESULT: PASS` | 3 |

脚本输出：

```text
==> dora run dataflow\euclidean_cluster_s1.yml
PASS s1: 3 帧 LidarRawObject -> dataflow\sink_output\s1\objects.jsonl
==> dora run dataflow\euclidean_cluster_s2.yml
PASS s2: 3 帧 LidarRawObject -> dataflow\sink_output\s2\objects.jsonl
==> dora run dataflow\euclidean_cluster_s3.yml
PASS s3: 3 帧 LidarRawObject -> dataflow\sink_output\s3\objects.jsonl

==== 结果汇总 ====
s1: PASS (3 帧)
s2: PASS (3 帧)
s3: PASS (3 帧)
ALL SCENARIOS PASSED
```

## 各场景日志与输出

### scenario_01_single_near（231 点，1 目标）

```text
stdout lidar_replay: [pointcloud_replay] file=../tests/scenarios/scenario_01_single_near.pcd points=231 rate=10Hz loops=3
stdout euclidean_cluster: [euclidean_cluster] Ready, schema=1.0.0, frame_id=lidar
stdout euclidean_cluster: [euclidean_cluster] timestamp=1.73569e+09 input_points=231 clusters=1 objects=1
stdout object_sink: [object_sink] objects frame 1 objects=1 bytes=559
stdout object_sink: [object_sink] cloud frame 1 points=231 timestamp=1.73569e+09
...
stdout object_sink: [object_sink] object_frames=3 cloud_frames=3 objects_total=3
stdout object_sink: [object_sink] PASS object frames == 3
stdout object_sink: [object_sink] PASS objects per frame == 1
stdout object_sink: [object_sink] PASS cloud points per frame == 231
stdout object_sink: [object_sink] RESULT: PASS
```

`dataflow/sink_output/s1/objects.jsonl`（3 行，时间戳每帧递增 0.1 s）：

| 帧 | 目标 | lwh (m) | 中心 (x, y, z) m |
| ---: | ---: | --- | --- |
| 1 | 1 | 2.02 × 1.03 × 0.40 | (5.00, 0.00, 0.30) |
| 2 | 1 | 2.02 × 1.03 × 0.40 | (5.00, 0.00, 0.30) |
| 3 | 1 | 2.02 × 1.03 × 0.40 | (5.00, 0.00, 0.30) |

### scenario_02_multi_range（501 点，3 目标：6 / 14 / 25 m）

```text
stdout lidar_replay: [pointcloud_replay] file=../tests/scenarios/scenario_02_multi_range.pcd points=501 rate=10Hz loops=3
stdout euclidean_cluster: [euclidean_cluster] timestamp=1.73569e+09 input_points=501 clusters=3 objects=3
stdout object_sink: [object_sink] objects frame 1 objects=3 bytes=1456
stdout object_sink: [object_sink] cloud frame 1 points=501 timestamp=1.73569e+09
...
stdout object_sink: [object_sink] object_frames=3 cloud_frames=3 objects_total=9
stdout object_sink: [object_sink] PASS object frames == 3
stdout object_sink: [object_sink] PASS objects per frame == 3
stdout object_sink: [object_sink] PASS cloud points per frame == 501
stdout object_sink: [object_sink] RESULT: PASS
```

`dataflow/sink_output/s2/objects.jsonl`：

| 帧 | 目标 | lwh (m) | 中心 (x, y, z) m |
| ---: | ---: | --- | --- |
| 1 | 1 | 2.02 × 1.03 × 0.40 | (6.00, −3.00, 0.30) |
| 1 | 2 | 1.23 × 0.84 × 0.40 | (14.00, 6.00, 0.30) |
| 1 | 3 | 2.42 × 1.24 × 0.40 | (25.00, −8.00, 0.30) |
| 2 / 3 | 与第 1 帧相同（同一份回放数据重复发布） | | |

### scenario_03_sparse_and_filter（916 点，2 簇，1 目标）

```text
stdout lidar_replay: [pointcloud_replay] file=../tests/scenarios/scenario_03_sparse_and_filter.pcd points=916 rate=10Hz loops=3
stdout euclidean_cluster: [euclidean_cluster] timestamp=1.73569e+09 input_points=916 clusters=2 objects=1
stdout object_sink: [object_sink] objects frame 1 objects=1 bytes=549
stdout object_sink: [object_sink] cloud frame 1 points=906 timestamp=1.73569e+09
...
stdout object_sink: [object_sink] object_frames=3 cloud_frames=3 objects_total=3
stdout object_sink: [object_sink] PASS object frames == 3
stdout object_sink: [object_sink] PASS objects per frame == 1
stdout object_sink: [object_sink] PASS cloud points per frame == 906
stdout object_sink: [object_sink] RESULT: PASS
```

| 帧 | 目标 | lwh (m) | 中心 (x, y, z) m |
| ---: | ---: | --- | --- |
| 1–3 | 1 | 1.61 × 0.83 × 0.40 | (30.00, 4.00, 0.30) |

916 点输入 → 906 点簇点云：7 点小簇被 `min_cluster_points=11` 丢弃、32 m² 大目标被面积过滤，
被丢弃的点与高处/超距/孤立噪声都不进入 `clustered_pointcloud`；
大目标所在簇（`clusters=2` 中的另一个）在过滤阶段被丢弃，所以每帧只有 1 个目标。

## 说明

- `objects.jsonl` 每行是一帧完整 `LidarRawObject`：sink 节点解析后重新紧凑 dump 一次，
  保证“行数 = 帧数”，便于 `wc -l` / `jq` 逐行校验；节点本身发布的 JSON 仍是缩进格式。
- 完整 `dora run` 日志在 `tests/logs/s{1,2,3}.log`（运行时生成，不入库）。
- 任意一项校验失败时，`object_sink` 打印 `RESULT: FAIL` 且进程返回 1，`run_dora.sh` /
  `run_dora.ps1` 随之以非 0 退出。
