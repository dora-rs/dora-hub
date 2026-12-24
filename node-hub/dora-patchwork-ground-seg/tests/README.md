# tests —— dora 上的测试与运行记录

本目录是**验收路径**：在 dora 上跑完整数据流。地面/非地面的结论全部在 dataflow 内产生，
并由 `ground_sink`（同样是 dora 节点）在同一数据流里断言，不用 PCL 工具或脚本另算一份结果。

另有一组与 dora 无关的核心回归测试放在仓库根的 [`unit-tests/`](../unit-tests)，
只覆盖两个上游正确性缺陷（远区阈值表越界、单样本标定），由 `cmake-nodes` CI 执行；
它不是验收路径，节点是否可用仍以本目录的 dora 场景为准。

| 文件 | 说明 |
| --- | --- |
| `run_dora.sh` | Linux/macOS：构建 + 跑 4 组场景 + 校验，一条命令 |
| `run_dora.ps1` | Windows PowerShell 版，等价 |
| `run-log.md` | 实际运行记录：命令、日志、逐帧点数与时延、坡面抽查表 |
| `scenarios/scenario_01_flat_near.pcd` | 平地 + 近距目标（25 m 内），39330 点 |
| `scenarios/scenario_02_flat_urban.pcd` | 平地 + 8~40 m 多目标 + 两段墙，43979 点 |
| `scenarios/scenario_03_slope_8deg.pcd` | 8° 上坡 + 坡面车辆/墙垛，41302 点 |
| `scenarios/scenario_04_slope_downhill_10deg.pcd` | 10° 下坡 + 坡面车辆，40532 点 |
| `scenarios/generate_scenarios.py` | 场景点云的生成脚本（只生成输入，不参与判定） |
| `logs/` | 运行时生成：`s1.log` ~ `s4.log`（不入库） |

场景点云是 PCD v0.7 二进制（`FIELDS x y z intensity`），由射线投射模拟一台
-25°~+15° 垂直视场、0.5° 水平角分辨率的机械式激光雷达产生（`generate_scenarios.py`），
传感器高度 1.723 m，与 Patchwork++ 默认 `sensor_height` 一致。

## 测试口径

- 分割结果的正确性由 dora dataflow 内的 `ground_sink` 节点断言，不用 PCL 工具、
  Python 脚本或任何“另算一份结果”的方式复核；
- 场景点云只是 dataflow 的输入数据，生成脚本也只生成输入，不做判定；
- `unit-tests/` 里的 ctest 用例只断言两个上游缺陷的回归（越界、标定），不承担节点级验收：
  编解码、划分完整性、时延这些行为仍然只在真实数据流里体现。

## 环境要求

| 依赖 | 版本 | 说明 |
| --- | --- | --- |
| dora CLI | 1.2.0 | `pip install dora-rs-cli==1.2.0`，`dora --version` 通过 |
| dora C node API | 1.2.0 | `include/node_api.h` + `lib/libdora_node_api_c.a`（或 `.lib`），放在 `third_party/dora/` 或用 `-DDORA_ROOT=` 指定 |
| CMake | ≥ 3.16 | |
| C++ 编译器 | 支持 C++17 | Linux `g++`/`clang++`；Windows 用 MSYS2 UCRT64 `g++` |
| Eigen3 | ≥ 3.3 | header only，Patchwork++ 依赖 |
| nlohmann_json | ≥ 3.2 | 配置解析与 info JSON |

Windows 上用 MSYS2 `g++` 链接官方 MSVC 版 dora C 库时的额外链接参数，见
`run-log.md` 的“Windows / MinGW 上的链接差异”。Linux 与 Windows+MSVC 不需要任何额外 shim。

## 怎么跑

在节点目录（`node-hub/dora-patchwork-ground-seg`）下：

```bash
# Linux：先准备 dora SDK（见 README），然后
DORA_ROOT=<dora-sdk 目录> ./tests/run_dora.sh
```

```powershell
# Windows（PowerShell）
.\tests\run_dora.ps1 -DoraBin E:\path\to\dora.exe
```

脚本会：`cmake` 配置 + 构建 → 依次 `dora run dataflow/ground_segmentation_s{1,2,3,4}.yml`
→ 检查退出码、日志中的 `RESULT: PASS`、`dataflow/sink_output/<场景>/frames.jsonl` 是否存在
→ 打印汇总表；任一场景失败则以非 0 退出。

等价的手工步骤：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=<dora-sdk 目录>
cmake --build build --parallel
dora run dataflow/ground_segmentation_s1.yml    # 平地 + 近距目标
dora run dataflow/ground_segmentation_s2.yml    # 平地 + 8~40 m 多目标
dora run dataflow/ground_segmentation_s3.yml    # 8° 上坡 + 坡面目标
dora run dataflow/ground_segmentation_s4.yml    # 10° 下坡 + 坡面目标
```

构建产物在 `build/`：

| 目标 | 作用 |
| --- | --- |
| `ground_segmentation_node` | 地面分割节点（`pointcloud` → `ground_pointcloud` / `nonground_pointcloud` / `ground_segmentation_info`） |
| `pointcloud_replay` | 离线雷达回放源（PCD / 文本 / 二进制点云 → `pointcloud`） |
| `ground_sink` | 输出汇 + dora 内校验节点（划分完整性、地面平面一致性、抽查点、时延） |
| `ground_segmentation_core` | 静态库：Patchwork++ 封装 + 点云编解码 |

## 通过标准

1. `dora run` 退出码为 0；
2. 日志中出现 `[ground_sink] RESULT: PASS`，且其中每一行 `[ground_sink] PASS ...` 都存在；
3. `dataflow/sink_output/<场景>/frames.jsonl` 行数等于配置的帧数（5）。

## 数据流里校验了什么

`ground_sink` 同时订阅回放点云、地面点、非地面点与 info JSON，按时间戳对齐后逐帧检查：

1. **划分完整性**：`ground + nonground == input`，且每帧四路输入都齐全（覆盖“输出地面点
   与非地面点”这一核心契约）。
2. **地面点几何一致性**：地面点到场景地面方程 `z = a*x + b*y + c` 的偏差，统计
   `ground_plane_outliers` 与 `ground_plane_inlier_ratio`，要求 ≥ 0.995 的点落在 ±0.20 m 内。
3. **抽查点判定**：对 `--probe x,y,z,ground|nonground` 指定的坐标，找最近的输入点，再按
   坐标精确匹配它落在哪一路输出，与预期比对（坡面抽查就是靠这个）。
4. **地面占比下限**：`--min-ground-ratio`，挡住“把整帧都判成地面/非地面”的退化解。
5. **点数一致性**：`--expect-input-points` 与回放文件的实际点数逐帧比对。
6. **时延**：`segment_ms` 平均值需 ≤ `--max-avg-ms`（只挡数量级异常，真实值记录在
   `frames.jsonl` 与 `run-log.md`）。

每个断言打印 `[ground_sink] PASS ...` / `FAIL ...`，全部通过时最后打印
`RESULT: PASS` 并返回 0。

## 各场景的预期与实测

| 场景 | 地面方程 | 抽查点（预期） | 实测地面占比 |
| --- | --- | --- | --- |
| `ground_segmentation_s1.yml` | `z = −1.723` | 平地(12, 3) 地面；车顶(7.2, 0, −0.323)、墙面(3, −5, −0.5) 非地面 | 0.856（首帧 0.896） |
| `ground_segmentation_s2.yml` | `z = −1.723` | 平地(30, −10) 地面；箱顶(30.5, 3.5, −0.823)、墙面(18, −12, −0.5) 非地面 | 0.836 ~ 0.865 |
| `ground_segmentation_s3.yml` | `z = 0.1405x − 1.723`（8° 上坡） | 坡面 (8, 3) / (16, 2) / (26, −6) 地面；车顶(10, 0, 2.182)、墙面(28, −8, 3.2) 非地面 | 0.965 |
| `ground_segmentation_s4.yml` | `z = −0.1763x − 1.723`（10° 下坡） | 坡面 (20, 5) / (28, −6) 地面；车顶(8.2, −0.7, −1.669) / (16.7, 4, −3.367) 非地面 | 0.947 |

逐帧点数、`segment_ms`、偏差统计与抽查明细见 `run-log.md`；机器可读的原始记录在
`dataflow/sink_output/<场景>/frames.jsonl`。

## 已知限制（实测记录）

| 现象 | 说明 | 影响 |
| --- | --- | --- |
| 第 1 帧与后续帧结果不同 | Patchwork++ 的 A-GLE 自适应阈值随帧累积（`elevation_thr_` / `flatness_thr_`），首帧用初始值 | 单帧指标按“稳定后”的帧看；run-log 里逐帧列出 |
| 下坡场景有 0.12% 地面点偏离理想平面（最大 1.69 m） | TGR 会把大面积、低平坦度的立面 patch 回判为地面（Patchwork++ 对上/下坡路面的补偿机制） | 地面平面内点比例仍为 99.88%，高于 99.5% 阈值；这些点集中在车辆侧面 |
| 物体根部存在地面/非地面的边界模糊 | 0.125 m 地面厚度阈值内，立面前沿可能被判为地面（s2 有 41 个点、0.034%） | 属算法固有行为，本次不改核心 |
| 远距稀疏坡面 patch 偶有漏判 | 实测在 s3 的 29 m 处、坡上车辆地面投影阴影边缘，有个别坡面点被判为非地面（8~26 m 抽查点全部正确） | 坡面抽查点选取有实际点云覆盖的位置；漏判现象如实记录于此 |
| 时延随系统负载波动 | 同一机器重复运行 `segment_ms` 平均值在 6.9 ~ 15.7 ms 之间（单帧最大 17.1 ms） | dataflow 阈值 `--max-avg-ms 100` 只挡数量级异常，真实值以 `frames.jsonl` 为准 |

## 不做什么

- 不做非 dora 的离线验证（不跑 PCL 的 demo、不做离线 KITTI 评估）；
- 不复用上游的 ROS 端、RViz 可视化与 `rosbag` 流程（相关代码在 `legacy/` 里以注释形式保留，
  不参与构建）；
- 不修改 Patchwork++ 的分割算法：核心头文件与上游逐行一致（仅修正了 3 处拼写），
  只有一处新增的配置入口（见 `README.md` 的“与上游的差异”）。
