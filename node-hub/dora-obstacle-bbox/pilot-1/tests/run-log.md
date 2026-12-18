# obstacle_bbox（O-10）dora 运行记录

本记录来自 dora 上的实际运行（`dora run` 拉起数据流），不是离线工具输出。

## 环境

| 项目 | 值 |
| --- | --- |
| 平台 | Windows 11（x86_64） |
| dora CLI | `dora-cli 1.2.0`（`pip install dora-rs-cli==1.2.0`） |
| dora C node API | 官方 `dora-libraries-c-x86_64-pc-windows-msvc`（dora v1.2.0）：`include/node_api.h` + `lib/dora_node_api_c.lib` |
| 编译器 | MSYS2 UCRT64 `g++ 16.2.0` |
| 构建 | `cmake 4.4.5` + `ninja 1.13.2`，C++17，Release（`-O3`） |
| 第三方库 | `nlohmann_json 3.11.3`（单头文件） |
| 运行日期 | 2026-12-18 |

dora SDK 不入库：本机用 `-DDORA_ROOT=E:/AI/dora/_dora_sdk/libs_c/dora-libraries-c-x86_64-pc-windows-msvc`
指向官方资产。`dora run` 会在数据流文件所在目录（`dataflow/`）拉起节点，因此 yml 里的
相对路径全部以 `dataflow/` 为基准。

> 工程本身不含平台相关代码（无 Windows API、yml 无 `.exe`/盘符、CMake 只用
> `if(MSVC)` 选警告级别），Linux 上按 README 装好 dora SDK 与 nlohmann_json 后用同一份
> `pilot-1/tests/run_dora.sh` 复跑即可；Linux 上的运行记录尚未采集。

### Windows / MinGW 上的链接差异（本机限制，如实记录）

官方只发布了 **Windows MSVC** 版 C 库，没有 MinGW（GNU）资产。本机没有 MSVC 工具链，
因此用 MSYS2 `g++` 链接该库，官方库缺 4 个 MSVC 运行时符号，需在链接时补本地兼容符号
（`__chkstk`、`__security_cookie`、`__security_check_cookie`、`__GSHandlerCheck`）
以及库内 `.drectve` 引用到的系统库：

```powershell
$extra = @(
  '-DCMAKE_PREFIX_PATH=E:/path/to/nlohmann;E:/msys64/ucrt64',
  '-DCMAKE_EXE_LINKER_FLAGS=<local>/shim_cpp.o <local>/shim_asm.o',
  '-DCMAKE_CXX_STANDARD_LIBRARIES=-liphlpapi -lntdll -ladvapi32 -luserenv -lws2_32 ' +
  '-lbcrypt -lncrypt -lschannel -lcfgmgr32 -lcredui -lcrypt32 -lcryptnet -lfwpuclnt ' +
  '-lmsimg32 -lmswsock -lopengl32 -lsecur32 -lsynchronization'
)
.\pilot-1\tests\run_dora.ps1 -DoraBin E:\path\to\dora.exe -ExtraCMakeArgs $extra
```

这个 shim 只用于本机验证，未纳入仓库：Linux 上直接用官方 `libdora_node_api_c.a`、
Windows + MSVC 上直接用官方 `.lib`，都不需要它。构建时会看到若干
`Warning: corrupt .drectve at end of def file`（MinGW 读 MSVC 静态库的 `.drectve` 段），
不影响产物。

## 运行命令

```bash
# 构建 + 4 组场景 + 1 个负向场景（构建、运行、校验一条命令）
DORA_ROOT=<dora-sdk> ./pilot-1/tests/run_dora.sh

# 本机（Windows / PowerShell）
.\pilot-1\tests\run_dora.ps1 -DoraRoot E:\AI\dora\_dora_sdk\libs_c\dora-libraries-c-x86_64-pc-windows-msvc `
    -DoraBin E:\AI\dora\_dora_sdk\venv\Scripts\dora.exe -ExtraCMakeArgs $extra   # $extra 见上节
```

单场景等价命令：

```bash
dora run dataflow/obstacle_bbox_s1.yml      # 单个近距车辆
dora run dataflow/obstacle_bbox_s2.yml      # 多目标 + 不同朝向
dora run dataflow/obstacle_bbox_s3.yml      # 稀疏远目标 + 过滤分支
dora run dataflow/obstacle_bbox_s4.yml      # 密集杂波 + thin / 近方箱体
dora run dataflow/obstacle_bbox_negative.yml # 负向：期望值故意写错，sink 必须 FAIL
```

脚本输出（本记录这一次运行，`pilot-1/tests/logs/full-run.log`）：

```text
==> 校验 manifest 与 dataflow
==> 构建 dora 节点（DORA_ROOT=E:/AI/dora/_dora_sdk/libs_c/dora-libraries-c-x86_64-pc-windows-msvc）
==> dora run dataflow\obstacle_bbox_s1.yml
PASS s1: 3 帧，obb_ms avg=0.318333 max=0.3775 -> dataflow\sink_output\s1\obstacle_list.jsonl
==> dora run dataflow\obstacle_bbox_s2.yml
PASS s2: 3 帧，obb_ms avg=0.8174 max=0.9097 -> dataflow\sink_output\s2\obstacle_list.jsonl
==> dora run dataflow\obstacle_bbox_s3.yml
PASS s3: 3 帧，obb_ms avg=0.746733 max=0.8067 -> dataflow\sink_output\s3\obstacle_list.jsonl
==> dora run dataflow\obstacle_bbox_s4.yml
PASS s4: 3 帧，obb_ms avg=0.570233 max=0.5775 -> dataflow\sink_output\s4\obstacle_list.jsonl
==> dora run dataflow\obstacle_bbox_negative.yml（负向：期望 sink 失败）
PASS negative: sink 正确检出错误期望值

==== 结果汇总 ====
s1: PASS (3 帧, obb_ms avg=0.318333 max=0.3775)
s2: PASS (3 帧, obb_ms avg=0.8174 max=0.9097)
s3: PASS (3 帧, obb_ms avg=0.746733 max=0.8067)
s4: PASS (3 帧, obb_ms avg=0.570233 max=0.5775)
negative: PASS (sink 检出错误期望值)
ALL SCENARIOS PASSED
```

## 结果汇总

| 场景 | dataflow | `dora run` 退出码 | sink 校验 | `obstacle_list.jsonl` 行数 |
| --- | --- | ---: | --- | ---: |
| scenario_01_single_car | `dataflow/obstacle_bbox_s1.yml` | 0 | `RESULT: PASS` | 3 |
| scenario_02_multi_obstacles | `dataflow/obstacle_bbox_s2.yml` | 0 | `RESULT: PASS` | 3 |
| scenario_03_sparse_and_filter | `dataflow/obstacle_bbox_s3.yml` | 0 | `RESULT: PASS` | 3 |
| scenario_04_dense_clutter | `dataflow/obstacle_bbox_s4.yml` | 0 | `RESULT: PASS` | 3 |
| 负向（yaw 期望值写错） | `dataflow/obstacle_bbox_negative.yml` | 1（预期） | `RESULT: FAIL` | 2 |

`dora validate`：`dora validate --node-manifest dora-node.yml` → `Node manifest OK.`；
4 个正向 dataflow 与 `dataflow/obstacle_bbox.yml` → `Input/output wiring OK` /
`Descriptor config OK` / `All type annotations OK`。

## 场景 1：单个近距车辆（2232 点，1 簇）

真值：车体 4.5 × 1.9 × 1.6 m，底面中心 (8, 2)，yaw 30°。

```text
stdout cluster_replay: [cluster_replay] file=../pilot-1/tests/scenarios/scenario_01_single_car.txt points=2232 clusters=1 rate=10Hz loops=3
stdout obstacle_bbox: [obstacle_bbox] Ready, node_version=1.0.0, schema=1.0.0, frame_id=lidar
stdout obstacle_bbox: [obstacle_bbox] timestamp=1.73569e+09 input_points=2232 clusters=1 obstacles=1 obb_ms=0.3775 total_ms=0.4016
stdout obstacle_sink: [obstacle_sink] frames=3 info_frames=3 obstacles_total=3 structure_errors=0
stdout obstacle_sink: [obstacle_sink] obb_ms avg=0.318333 max=0.3775 total_ms avg=0.342067 max=0.4016
stdout obstacle_sink: [obstacle_sink] filter stats: filtered_small=0 filtered_size=0 sparse=0 truncated=0 thin=0
stdout obstacle_sink: [obstacle_sink] RESULT: PASS
```

| 帧 | 输入点 | 簇 | 障碍物 | `obb_ms` | `total_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2232 | 1 | 1 | 0.294 | 0.317 |
| 2 | 2232 | 1 | 1 | 0.378 | 0.402 |
| 3 | 2232 | 1 | 1 | 0.284 | 0.307 |

估计结果（三帧完全一致）：`pose.position = (8.000, 2.000, 0.800)`，
`dimensions = (4.500, 1.901, 1.600)`，`yaw = 29.99°`，`radius = 2.442`，
`quality = {point_count: 2232, fill_ratio: 0.139, score: 1.0, status: valid, flags: []}`。
误差：位置 0.001 m、尺寸 0.001 m、yaw 0.01°。

## 场景 2：多目标 + 不同朝向（4719 点，4 簇）

| 簇 | 目标 | 真值 位置 / lwh / yaw | 估计 位置 / lwh / yaw | 位置误差 | 尺寸误差 | yaw 误差 |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 0 | 正前方车辆 | (12, 3.5) / 4.5×1.9×1.6 / 0° | (12.000, 3.500) / 4.500×1.900×1.600 / 0.00° | 0.000 | 0.000 | 0.00° |
| 1 | 右前方车辆 | (20, −6) / 4.4×1.8×1.55 / 60° | (20.000, −6.000) / 4.400×1.801×1.550 / 59.99° | 0.000 | 0.001 | 0.01° |
| 2 | 行人 | (6.5, 3) / 0.6×0.45×1.75 / 0° | (6.500, 3.000) / 0.600×0.450×1.750 / 0.00° | 0.000 | 0.000 | 0.00° |
| 3 | 墙面 | (17, 6.5) / 6.0×0.4×2.4 / 10° | (17.000, 6.500) / 6.000×0.400×2.400 / 10.00° | 0.000 | 0.000 | 0.00° |

```text
stdout obstacle_sink: [obstacle_sink] obb_ms avg=0.8174 max=0.9097 total_ms avg=0.876567 max=0.9907
stdout obstacle_sink: [obstacle_sink] filter stats: filtered_small=0 filtered_size=0 sparse=0 truncated=0 thin=0
stdout obstacle_sink: [obstacle_sink] RESULT: PASS
```

`fill_ratio`（0.2 m 体素）随目标形状变化：车体 0.139、行人 0.500、墙面 0.355。

## 场景 3：稀疏远目标 + 过滤分支（5010 点，4 簇 → 2 个障碍物）

| 簇 | 目标 | 结果 |
| ---: | --- | --- |
| 0 | 车辆 (13, 2)，4.5×1.9×1.6，yaw 15° | 输出：位置 (13.000, 2.000)，尺寸 4.500×1.901×1.600，yaw 14.98°，`valid` |
| 1 | 20 m 长的超大簇 | 丢弃（`filtered_size_clusters = 1`，超过 `max_length = 12 m`） |
| 2 | 49.2 m 远距目标，1.2×0.4×0.6 | 输出：位置 (49.200, −3.000)，尺寸 1.200×0.400×0.600，`degraded`，flags `[sparse, truncated]`，21 点，`score = 0.262` |
| 3 | 6 点噪声 | 丢弃（`filtered_small_clusters = 1`，少于 `min_cluster_points = 10`） |

```text
stdout obstacle_sink: [obstacle_sink] obb_ms avg=0.746733 max=0.8067 total_ms avg=0.8007 max=0.8773
stdout obstacle_sink: [obstacle_sink] filter stats: filtered_small=1 filtered_size=1 sparse=1 truncated=1 thin=0
stdout obstacle_sink: [obstacle_sink] RESULT: PASS
```

远距目标只有 21 点（采样间距随距离增大到 0.295 m），`sparse` + `truncated` 同时命中；
`score = min(1, 21/40) × 0.5 = 0.262`，与公式一致。该目标尺寸仍恢复准确
（1.200×0.400×0.600，误差 ≤ 0.001 m），朝向在数据流里按“不判定”处理（容差 999°）。

## 场景 4：密集杂波 + thin / 近方箱体（4102 点，4 簇）

| 簇 | 目标 | 真值 | 估计 | 状态 |
| ---: | --- | --- | --- | --- |
| 0 | 车辆 | (7.5, −2.5) / 4.5×1.9×1.6 / 45° | (7.500, −2.500) / 4.500×1.900×1.600 / 45.00° | `valid` |
| 1 | 车辆 | (16, 4) / 4.6×1.9×1.6 / 65° | (16.000, 4.000) / 4.600×1.900×1.600 / 65.00° | `valid` |
| 2 | 正对立面的箱体 | (5, 2.2) / 0.9×0.85×0.9 / 20° | (4.577, 2.046) / 0.850×0.100×0.900 / −70° | `degraded`，flags `[thin]`，`score = 0.6` |
| 3 | 方截面立杆 | (10, −5) / 0.3×0.3×2.5 | (10.000, −5.000) / 0.300×0.300×2.500 | `valid`（方截面朝向无意义，按不判定处理） |

```text
stdout obstacle_sink: [obstacle_sink] obb_ms avg=0.570233 max=0.5775 total_ms avg=0.6111 max=0.6193
stdout obstacle_sink: [obstacle_sink] filter stats: filtered_small=0 filtered_size=0 sparse=0 truncated=0 thin=1
stdout obstacle_sink: [obstacle_sink] RESULT: PASS
```

簇 2 是本场景刻意构造的“单面可见”用例：传感器正对它的 −u 立面，点云在 XY 上近似一条
直线，深度不可观测。节点输出的是该立面 0.85 × 0.90 m 的矩形、短边补到
`min_thickness = 0.10 m`，中心落在可见立面上（与真实盒体中心差 0.45 m），并打 `thin`
标识；这是单帧激光的固有歧义，不是估计错误。簇 3 的方截面立杆朝向对盒子本身无意义，
输出 0.3×0.3 m、yaw 0.05°（与真值 0° 等价）。

## 负向场景（断言有效性）

把 s1 的 yaw 真值故意写成 0°（实际 30°），`dora run` 退出码 1、sink 打印：

```text
stdout obstacle_sink: [obstacle_sink] FAIL obstacle 0 yaw error 29.992648 deg <= 8.000000
stdout obstacle_sink: [obstacle_sink] RESULT: FAIL
```

证明 dataflow 里的断言确实在起作用（不是“无论输出什么都 PASS”）。

## 时延实测

每帧时延在节点内用 `std::chrono::steady_clock` 实测，随 `obstacle_bbox_info` 发出，
由 `obstacle_sink` 汇总（单次运行，Windows 11 / i7 笔记本，Release）：

| 场景 | 点数 | 簇数 | 障碍物 | `obb_ms` 平均 | `obb_ms` 最大 | `total_ms` 平均 | `total_ms` 最大 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s1 单目标 | 2232 | 1 | 1 | 0.318 | 0.378 | 0.342 | 0.402 |
| s2 多目标 | 4719 | 4 | 4 | 0.817 | 0.910 | 0.877 | 0.991 |
| s3 稀疏+过滤 | 5010 | 4 | 2 | 0.747 | 0.807 | 0.801 | 0.877 |
| s4 密集杂波 | 4102 | 4 | 4 | 0.570 | 0.578 | 0.611 | 0.619 |

- `obb_ms` = 仅 `ObstacleBboxPipeline::process()`（分组 + 有向包围盒 + 体素填充率 + 过滤）；
  `total_ms` = 解码 + 估计 + 两路 JSON 序列化 + dora 发送。
- 单帧耗时随簇数增长（每簇要做凸包 + 每条凸包边一次投影），与点数关系较弱：
  主方向搜索对超过 8000 点的簇抽稀，搜索结果再用全部点重算尺寸。
- 同一台机器重复运行，`obb_ms` 平均值在 **0.3 ~ 0.9 ms** 之间波动（CPU 被其他 dora
  进程占用时更高），因此 dataflow 里的验收阈值取 `--max-avg-ms 100`，只用于挡住数量级
  异常，真实时延以本表与 `dataflow/sink_output/s*/info.jsonl` 为准。

## 输入格式兼容性（与 euclidean_cluster 的字节级核验）

一次性核验（不属于工程构建，也不在仓库里）：用本工程的 `encodeClusterFrame()` 编码
场景 2 的点簇，再用 dora-hub 里 `dora-euclidean-cluster` 的
`euclidean_cluster::decodeXyzi()` 解码，逐点比对 x/y/z 与簇编号：

```powershell
g++ -std=c++17 -O1 -I dora_nav_obstacle_bbox\include -I dora-hub\node-hub\dora-euclidean-cluster\include `
    build\compat_check\compat_check.cpp src\cluster_frame.cpp `
    dora-hub\node-hub\dora-euclidean-cluster\src\pointcloud_codec.cpp `
    -o build\compat_check\compat_check.exe
build\compat_check\compat_check.exe pilot-1\tests\scenarios\scenario_02_multi_obstacles.txt
```

```text
PASS: 4719 points decoded by euclidean_cluster::decodeXyzi, w carries the cluster id
```

即：把 `euclidean_cluster/clustered_pointcloud` 直接接到本节点的 `clustered_pointcloud`
在字节层面成立（12 字节帧头 + 每点 16 字节，第 4 个 float 为簇编号），点数值与簇编号
完全一致。该核验没有运行真实的 euclidean_cluster 节点（本环境不构建 dora-hub）。

## 说明

- `obstacle_list.jsonl` 每行一帧完整 `ObstacleList`；`info.jsonl` 每行一帧统计。
- 完整 `dora run` 日志在 `pilot-1/tests/logs/s{1,2,3,4}.log`、`negative.log`
  （运行时生成，不入库）。
- 任意一项校验失败时，`obstacle_sink` 打印 `RESULT: FAIL` 且进程返回 1，`run_dora.sh` /
  `run_dora.ps1` 随之以非 0 退出。
- 未验证项见 README “已知限制 / 未验证”与 `docs/interface.md` §5.4：DWA / dora-moveit2
  未联调；Linux 只提供了等价脚本，未采集运行记录。
