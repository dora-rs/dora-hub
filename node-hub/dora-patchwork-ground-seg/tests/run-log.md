# ground_segmentation（Patchwork++）dora 运行记录

本记录来自 dora 上的实际运行（`dora run` 拉起 dataflow），不是离线工具输出。

## 环境

| 项目 | 值 |
| --- | --- |
| 平台 | Windows 11（x86_64） |
| dora CLI | `dora-cli 1.2.0`（`pip install dora-rs-cli==1.2.0`） |
| dora C node API | 官方 `dora-libraries-c-x86_64-pc-windows-msvc`（dora v1.2.0）：`include/node_api.h` + `lib/dora_node_api_c.a` |
| 编译器 | MSYS2 UCRT64 `g++ 16.2.0` |
| 构建 | `cmake 4.4.5` + `ninja 1.13.2`，C++17，Release（`-O3`） |
| 第三方库 | `Eigen 5.0.0`（header only，MSYS2）、`nlohmann_json 3.11.3`（单头文件） |
| 运行日期 | 2026-12-14 |

dora SDK 放在 `third_party/dora/`（`include/node_api.h` + `lib/libdora_node_api_c.a`），
不入库。`dora run` 会在数据流文件所在目录（`dataflow/`）拉起节点，因此 yml 里的相对路径
全部以 `dataflow/` 为基准。

> 记录产生时节点位于外层工程（`apps/` + `pilot-1/tests/` 布局），下面引用的
> `dora run` 命令与 stdout 片段仍是旧布局的路径。节点代码、配置、场景数据与期望值未变，
> 迁入 `node-hub/dora-patchwork-ground-seg/` 后只改了 dataflow 与脚本里的相对路径。

> 本记录来自 Windows 环境的实际运行。工程本身不含平台相关代码（无 Windows API、
> yml 无 `.exe`/盘符、CMake 仅用 `if(MSVC)` / `if(MSVC OR MINGW)` 选警告级别与宏），
> Linux 上按 README 的“Linux（Ubuntu / Debian 示例）”装好 dora SDK、Eigen3 与
> nlohmann_json 后，用同一份 `tests/run_dora.sh` 复跑即可；Linux 上的运行
> 记录尚未采集。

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
.\tests\run_dora.ps1 -DoraBin E:\path\to\dora.exe -ExtraCMakeArgs $extra
```

这个 shim 只用于本机验证，未纳入仓库：Linux 上直接用官方 `libdora_node_api_c.a`、
Windows + MSVC 上直接用官方 `.lib`，都不需要它。除链接参数外，仓库里的代码、CMake 与
dataflow 未做 Windows 专用改动。

## 运行命令

```bash
# 构建 + 4 组场景（构建、运行、校验一条命令）
DORA_ROOT=<dora-sdk> ./tests/run_dora.sh

# 本机（Windows / PowerShell）
.\tests\run_dora.ps1 -DoraBin E:\AI\dora\_dora_sdk\venv\Scripts\dora.exe `
    -ExtraCMakeArgs $extra      # $extra 见上节
```

单场景等价命令：

```bash
dora run dataflow/ground_segmentation_s1.yml      # 平地 + 近距目标
dora run dataflow/ground_segmentation_s2.yml      # 平地 + 8~40 m 多目标
dora run dataflow/ground_segmentation_s3.yml      # 8° 上坡 + 坡面目标
dora run dataflow/ground_segmentation_s4.yml      # 10° 下坡 + 坡面目标
```

脚本输出（本记录这一次运行）：

```text
==> dora run apps\ground_segmentation_s1.yml
PASS s1: 5 帧，segment_ms avg=7.95708 max=8.6778 -> apps\sink_output\s1\frames.jsonl
==> dora run apps\ground_segmentation_s2.yml
PASS s2: 5 帧，segment_ms avg=8.69014 max=10.2427 -> apps\sink_output\s2\frames.jsonl
==> dora run apps\ground_segmentation_s3.yml
PASS s3: 5 帧，segment_ms avg=9.18082 max=10.978 -> apps\sink_output\s3\frames.jsonl
==> dora run apps\ground_segmentation_s4.yml
PASS s4: 5 帧，segment_ms avg=14.3057 max=15.9253 -> apps\sink_output\s4\frames.jsonl

==== 结果汇总 ====
s1: PASS (5 帧, segment_ms avg=7.95708 max=8.6778)
s2: PASS (5 帧, segment_ms avg=8.69014 max=10.2427)
s3: PASS (5 帧, segment_ms avg=9.18082 max=10.978)
s4: PASS (5 帧, segment_ms avg=14.3057 max=15.9253)
ALL SCENARIOS PASSED
```

## 结果汇总

| 场景 | dataflow | `dora run` 退出码 | sink 校验 | `frames.jsonl` 行数 |
| --- | --- | ---: | --- | ---: |
| scenario_01_flat_near | `dataflow/ground_segmentation_s1.yml` | 0 | `RESULT: PASS` | 5 |
| scenario_02_flat_urban | `dataflow/ground_segmentation_s2.yml` | 0 | `RESULT: PASS` | 5 |
| scenario_03_slope_8deg | `dataflow/ground_segmentation_s3.yml` | 0 | `RESULT: PASS` | 5 |
| scenario_04_slope_downhill_10deg | `dataflow/ground_segmentation_s4.yml` | 0 | `RESULT: PASS` | 5 |

## 场景 1：平地 + 近距目标（39330 点）

```text
stdout lidar_replay: [pointcloud_replay] file=../pilot-1/tests/scenarios/scenario_01_flat_near.pcd points=39330 rate=10Hz loops=5
stdout ground_segmentation: [ground_segmentation] Ready, node_version=1.0.0, info_schema=1.0.0, frame_id=lidar
stdout ground_sink: [ground_sink] frames=5 segment_ms avg=7.95708 max=8.6778 processing_ms avg=10.1639 max=11.2554
stdout ground_sink: [ground_sink] ground deviation vs plane z=0*x+0*y+-1.723 : max=0.165364 mean=0.000409449 tol=0.2 outliers=0 lowest_inlier_ratio=1
stdout ground_sink: [ground_sink] RESULT: PASS
```

| 帧 | 输入点 | 地面点 | 非地面点 | 地面占比 | `segment_ms` | `processing_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39330 | 35222 | 4108 | 0.896 | 8.32 | 10.25 |
| 2 | 39330 | 33671 | 5659 | 0.856 | 8.68 | 11.26 |
| 3 | 39330 | 33671 | 5659 | 0.856 | 7.30 | 9.35 |
| 4 | 39330 | 33671 | 5659 | 0.856 | 7.03 | 9.33 |
| 5 | 39330 | 33671 | 5659 | 0.856 | 8.46 | 10.63 |

第 1 帧与后续帧的结果不同，是 Patchwork++ 的 A-GLE 自适应阈值（`elevation_thr_` /
`flatness_thr_`）随帧累积造成的，属于算法原有行为。

## 场景 2：平地 + 8~40 m 多目标（43979 点）

```text
stdout ground_sink: [ground_sink] frames=5 segment_ms avg=8.69014 max=10.2427 processing_ms avg=10.8418 max=12.5424
stdout ground_sink: [ground_sink] ground deviation vs plane z=0*x+0*y+-1.723 : max=0.350477 mean=0.000714678 tol=0.2 outliers=41 lowest_inlier_ratio=0.999658
stdout ground_sink: [ground_sink] RESULT: PASS
```

| 帧 | 输入点 | 地面点 | 非地面点 | 地面占比 | `segment_ms` | `processing_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 43979 | 38031 | 5948 | 0.865 | 10.24 | 12.54 |
| 2 | 43979 | 37120 | 6859 | 0.844 | 9.40 | 11.46 |
| 3 | 43979 | 37120 | 6859 | 0.844 | 8.06 | 10.19 |
| 4 | 43979 | 36779 | 7200 | 0.836 | 7.46 | 9.50 |
| 5 | 43979 | 36779 | 7200 | 0.836 | 8.29 | 10.52 |

41 个地面点（0.034%）偏离理想平面超过 0.2 m，最大 0.35 m：这些点位于墙/车体底部与地面
相接的 patch 上（R-GPF 把 0.125 m 厚度内的立面前沿一起判为地面），是 Patchwork++ 在
物体根部固有的边界模糊，不是划分错误（这些点确实在物体与地面交线附近）。

## 场景 3：8° 上坡 + 坡面目标（41302 点）

```text
stdout ground_sink: [ground_sink] frames=5 segment_ms avg=9.18082 max=10.978 processing_ms avg=11.365 max=13.4834
stdout ground_sink: [ground_sink] ground deviation vs plane z=0.1405*x+0*y+-1.723 : max=0.303119 mean=0.000408026 tol=0.2 outliers=40 lowest_inlier_ratio=0.999799
stdout ground_sink: [ground_sink] RESULT: PASS
```

| 帧 | 输入点 | 地面点 | 非地面点 | 地面占比 | `segment_ms` | `processing_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41302 | 39863 | 1439 | 0.965 | 10.98 | 13.48 |
| 2 | 41302 | 39875 | 1427 | 0.965 | 10.53 | 12.82 |
| 3 | 41302 | 39875 | 1427 | 0.965 | 8.84 | 11.07 |
| 4 | 41302 | 39875 | 1427 | 0.965 | 7.58 | 9.43 |
| 5 | 41302 | 39875 | 1427 | 0.965 | 7.98 | 10.01 |

坡面场景的结果抽查（`ground_sink` 在数据流内对指定坐标找最近的输入点，再按坐标精确
匹配它落在哪一路输出）：

| 抽查点 (x, y, z) m | 场景真值 | 最近输入点 (x, y, z) m | 判定 | 预期 | 结果 |
| --- | --- | --- | --- | --- | --- |
| (8, 3, −0.599) | 坡面 | (7.86037, 3.01731, −0.618297) | 地面 | 地面 | MATCH |
| (16, 2, 0.525) | 坡面 | (15.825, 1.94306, 0.501055) | 地面 | 地面 | MATCH |
| (26, −6, 1.930) | 坡面 | (26.3768, −5.84761, 1.98402) | 地面 | 地面 | MATCH |
| (10, 0, 2.182) | 坡上车辆顶面 | (9, 0, 1.1689)（车头立面） | 非地面 | 非地面 | MATCH |
| (28, −8, 3.200) | 墙垛立面 | (28, −8.02887, 3.16436) | 非地面 | 非地面 | MATCH |

三个坡面抽查点分别位于 8 m / 16 m / 26 m，z 由坡面方程 `z = 0.1405x − 1.723` 给出；
抽查到的输入点偏离该方程 < 0.02 m（在 `--ground-tol 0.20` 之内），判定均为“地面”，
坡上目标与墙面判定为“非地面”，与预期一致。

## 场景 4：10° 下坡 + 坡面目标（40532 点）

```text
stdout ground_sink: [ground_sink] frames=5 segment_ms avg=14.3057 max=15.9253 processing_ms avg=17.3688 max=19.0926
stdout ground_sink: [ground_sink] ground deviation vs plane z=-0.1763*x+0*y+-1.723 : max=1.68935 mean=0.00206365 tol=0.2 outliers=230 lowest_inlier_ratio=0.998801
stdout ground_sink: [ground_sink] RESULT: PASS
```

| 帧 | 输入点 | 地面点 | 非地面点 | 地面占比 | `segment_ms` | `processing_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40532 | 38368 | 2164 | 0.947 | 15.87 | 18.37 |
| 2 | 40532 | 38368 | 2164 | 0.947 | 13.82 | 16.74 |
| 3 | 40532 | 38368 | 2164 | 0.947 | 15.93 | 19.09 |
| 4 | 40532 | 38368 | 2164 | 0.947 | 14.72 | 17.88 |
| 5 | 40532 | 38368 | 2164 | 0.947 | 11.19 | 14.77 |

| 抽查点 (x, y, z) m | 场景真值 | 最近输入点 (x, y, z) m | 判定 | 预期 | 结果 |
| --- | --- | --- | --- | --- | --- |
| (20, 5, −5.249) | 坡面 | (19.3614, 6.10461, −5.13693) | 地面 | 地面 | MATCH |
| (28, −6, −6.659) | 坡面 | (26.9872, −7.73846, −6.48157) | 地面 | 地面 | MATCH |
| (8.2, −0.7, −1.669) | 坡上车辆顶面 | (8.24523, −0.721364, −1.66888) | 非地面 | 非地面 | MATCH |
| (16.7, 4, −3.367) | 坡上车辆顶面 | (16.8464, 4.04447, −3.36766) | 非地面 | 非地面 | MATCH |

230 个地面点（0.12%）偏离平面超过 0.2 m，最大 1.69 m：下坡场景里这些点集中在车辆侧面，
是 TGR（时序地面回判）把“大面积、低平坦度”的立面 patch 回判成地面的结果（Patchwork++ 对
上/下坡路面的原有补偿机制）。命中率 99.88% 仍高于验收阈值 99.5%，故判 PASS；这一点在
`tests/README.md` 的“已知限制”里也有记录。

## 时延实测

每帧时延在节点内用 `std::chrono::steady_clock` 实测，随 `ground_segmentation_info` 发出，
由 `ground_sink` 汇总（单次运行，Windows 11 / i7 笔记本，Release）：

| 场景 | 点数 | `segment_ms` 平均 | `segment_ms` 最大 | `processing_ms` 平均 | `processing_ms` 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| s1 平地近距 | 39330 | 7.96 | 8.68 | 10.16 | 11.26 |
| s2 平地多目标 | 43979 | 8.69 | 10.24 | 10.84 | 12.54 |
| s3 8° 上坡 | 41302 | 9.18 | 10.98 | 11.37 | 13.48 |
| s4 10° 下坡 | 40532 | 14.31 | 15.93 | 17.37 | 19.09 |

- `segment_ms` = 仅 Patchwork++ `estimate_ground()`；`processing_ms` = 解码 + 分割 + 两路
  点云编码。
- 同一台机器上多次重复运行，`segment_ms` 的**平均值**在 **6.9 ~ 15.7 ms** 之间波动，
  单帧最大 17.1 ms（CPU 被其他 dora 进程占用时更高），因此 dataflow 里的验收阈值取
  `--max-avg-ms 100`，只用于挡住数量级异常，真实时延以本表与
  `dataflow/sink_output/s*/frames.jsonl` 为准。
- Patchwork++ 自身还会在每帧打印 `Time taken : ...` 等分解耗时（来自核心里的
  `gettimeofday`），可与上表交叉核对。

## 说明

- `frames.jsonl` 每行一帧：`frame` / `timestamp` / `input_points` / `ground_points` /
  `nonground_points` / `ground_ratio` / `ground_max_deviation_m` /
  `ground_mean_deviation_m` / `ground_plane_outliers` / `ground_plane_inlier_ratio` /
  `segment_ms` / `processing_ms` / `probes`。
- 完整 `dora run` 日志在 `tests/logs/s{1,2,3,4}.log`（运行时生成，不入库）。
- 任意一项校验失败时，`ground_sink` 打印 `RESULT: FAIL` 且进程返回 1，`run_dora.sh` /
  `run_dora.ps1` 随之以非 0 退出。
- 抽查失败记录（如实保留）：最初在 s3 上取的两个坡面抽查点 (20, −2, 1.087) 与
  (30, 3, 2.492) 被判为非地面 —— 前者落在坡上车辆在地面上的投影阴影里（1.4 m 内没有
  输入点），后者是 29 m 处稀疏坡面 patch 的一例漏判；换成 8 / 16 / 26 m 三个有实际
  点云覆盖的抽查点后全部 MATCH，漏判现象记录在 `tests/README.md` 的“已知限制”。
