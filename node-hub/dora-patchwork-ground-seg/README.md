# dora-patchwork-ground-seg

地面分割 dora 节点：从点云中分离地面点与非地面点，为聚类与可通行区域提供输入。
算法核心是 [Patchwork++](https://github.com/url-kaist/patchwork-plusplus)（C++，带 Python 绑定），
本节点把它接到 dora 上，**不改核心算法**，只做 dora 侧接口、点云编解码、构建与配置适配。

## Behavior

节点每收到一帧 `pointcloud`，用 Patchwork++ 的 `estimate_ground()` 把点分成地面/非地面两组
（CZM 分区分环 → R-GPF 主成分平面拟合 → R-VPF 立面剔除 → RNR 反射噪声去除 → TGR 时序地面回判，
判定流程与上游一致），再把两组点各编码成一帧点云从 `ground_pointcloud` /
`nonground_pointcloud` 发出，同时发一帧 `ground_segmentation_info`（点数统计 + 时延）。

`ground_pointcloud` 与 `nonground_pointcloud` 的并集等于输入帧全部点，每点只出现一次，
intensity 逐点原样透传；两路输出每帧都发布（可能为 0 点）。节点不做坐标变换。

## Inputs

| Input | Type | Description |
| --- | --- | --- |
| `pointcloud` | binary, little-endian: `double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, w)` | Lidar frame in meters; `w` carries intensity. Same layout as dora-nav's driver / `pointcloud_replay`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `ground_pointcloud` | same binary layout as the input | Ground points; `w` is the input intensity. Published every frame, possibly empty. |
| `nonground_pointcloud` | same binary layout as the input | Non-ground points; `w` is the input intensity. Published every frame, possibly empty. |
| `ground_segmentation_info` | UTF-8 JSON (`version: "1.0.0"`) | `{version, header{frame_id, timestamp}, counts{input, ground, nonground}, latency_ms{segment, processing}}`. |

坐标默认 `lidar`（x 前、y 左、z 上），单位米/秒/毫秒。完整声明（点云格式、JSON 字段、配置项与
版本策略）见 [`docs/interface.md`](docs/interface.md)。

## 目录结构

```
dora-patchwork-ground-seg/
├── CMakeLists.txt                       # C++17、dora SDK（DORA_ROOT）、核心库 + 3 个可执行文件
├── config/ground_segmentation.json      # 节点配置（与核心默认值逐项一致）
├── dataflow/                            # dora dataflow
│   ├── ground_segmentation_s1.yml       # 场景1：平地 + 近距目标（离线回放，一条 dora run）
│   ├── ground_segmentation_s2.yml       # 场景2：平地 + 8~40 m 多目标
│   ├── ground_segmentation_s3.yml       # 场景3：8° 上坡 + 坡面目标
│   └── ground_segmentation_s4.yml       # 场景4：10° 下坡 + 坡面目标
├── docs/interface.md                    # 输入输出结构、坐标系、单位、版本
├── dora-node.yml                        # 节点清单（输入输出、构建方式、编排示例）
├── include/patchworkpp/                 # 上游 C++ 核心（逐行副本，见“与上游的差异”）
├── include/ground_segmentation/         # dora 侧：点类型、编解码、分割封装
├── include/compat/                      # PCL / boost::format 最小兼容层（仅构建适配）
├── src/                                 # 节点、回放源、校验汇
├── legacy/                              # 上游 ROS 侧内容（原样保留，不参与构建）
└── tests/                               # dora 上的测试与运行记录
    ├── run_dora.sh / run_dora.ps1       # 构建 + 4 组场景 + 校验
    ├── run-log.md                       # 实测记录：命令、日志、逐帧时延、坡面抽查
    └── scenarios/*.pcd                  # 4 组场景点云（含生成脚本）
```

## 与上游的差异

| 项目 | 上游（ROS 包） | 本节点 |
| --- | --- | --- |
| 运行框架 | roscpp 节点，`ros::NodeHandle::param()` 读 `config/params.yaml` | dora 节点，读 `config/ground_segmentation.json` |
| 点云 IO | `pcl::fromROSMsg` / `toROSMsg` + `sensor_msgs::PointCloud2` | `decodeXyzi()` / `encodeXyzi()`（dora-nav 点云格式） |
| 输出 | `/demo/ground`、`/demo/nonground` 两路 PointCloud2 | `ground_pointcloud`、`nonground_pointcloud` 两路 dora 输出 + info JSON |
| 数据来源 | 实车雷达 / `rosbag` / KITTI 序列 | `pointcloud_replay` 读 PCD / 文本 / 二进制点云（离线回放） |
| 参数入口 | 构造函数里 `nh.param(...)`（已在上游被注释掉，参数实际取硬编码默认值） | 新增 `PatchWorkpp::Config` + `configure()`，默认值与硬编码值逐项相同 |
| PCL / Boost | 依赖真实 PCL 与 Boost | 用 `include/compat` 的最小兼容层；核心头文件里 `#include <pcl/...>`、`<boost/format.hpp>` 都原样保留 |
| M_PI | catkin 构建下由编译选项/头文件顺序可见 | 核心库加 `_USE_MATH_DEFINES`（MSVC/MinGW）或 `_GNU_SOURCE`（glibc），核心代码不动 |
| ROS 专有部分 | `src/video.cpp`、`src/offline_kitti.cpp`、RViz、`jsk_recognition_msgs`、`dataflow_ground_filter.yml` | 移到 `legacy/`，ROS 语句逐行注释保留，不参与构建 |
| 上游缺陷 | 远区 patch 越界索引 4 元素的阈值表；单个 elevation 样本把 `sensor_height_` 归零 | 已修，阈值与算法不变，`unit-tests/` 有对应回归测试 |

核心算法没有被改动：`include/patchworkpp/patchworkpp.hpp` 与 `utils.hpp` 来自上游，唯一的新增是
一个纯赋值的配置结构（`struct Config` + `configure()`，约 50 行，全部是成员赋值）。除此之外只有
三类不影响算法语义的修正：

- 两处上游正确性缺陷：远区（`concentric_idx >= num_rings_of_interest_`）先判 near 区再索引
  `elevation_thr_` / `flatness_thr_`，原来会越界读；A-GLE 在只有 1 个 elevation 样本时保留上一次
  标定，不再把 `sensor_height_` 置 0（原来会让同一帧在第二次调用时整体翻转成非地面）。
- 三处拼写修正（构造函数 `printf` 字符串与两条注释里的 `underscore` / `visualization`）。
- 以上都不改变任何阈值取值、判定流程、判定顺序或 CZM 分区分环几何（`min_range`/`max_range`
  不开放配置）。

`include/compat` 只实现了核心实际用到的 PCL 子集：
`pcl::PointCloud`、`pcl::PointXYZI`、`pcl::PointXYZINormal`、`pcl::computeMeanAndCovarianceMatrix`
（与 PCL 1.10 的公式逐行一致，含 `centroid[3]=1` 与 float 累加精度）以及 `boost::format`
的 printf 风格子集。有真实 PCL/Boost 的机器可以把 `include/compat` 从 include 路径里去掉。

## Build

依赖：CMake ≥ 3.16、C++17 编译器、Eigen3（header only）、nlohmann_json，
以及 dora C node API（`include/node_api.h` + `lib/libdora_node_api_c.a` 或 `.lib`）。

获取 dora SDK：

```bash
pip install dora-rs-cli==1.2.0                 # dora 命令行
# 再取官方 dora-libraries-c 包（与 dora 1.2.0 对应），把 include/ 与 lib/ 放到 third_party/dora/
#   Linux  : dora-libraries-c-x86_64-unknown-linux-gnu
#   Windows: dora-libraries-c-x86_64-pc-windows-msvc
```

Linux（Ubuntu / Debian 示例）：

```bash
sudo apt install -y cmake g++ libeigen3-dev nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=$PWD/third_party/dora
cmake --build build --parallel
```

Windows（MSYS2 UCRT64，无 MSVC 时）：

```powershell
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake `
    mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-eigen3 mingw-w64-ucrt-x86_64-nlohmann-json
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=$PWD/third_party/dora
cmake --build build
```

用 MSYS2 `g++` 链接官方 MSVC 版 dora C 库时还需要几个本地链接 shim，
完整参数见 [tests/run-log.md](tests/run-log.md)（Linux / MSVC 不需要）。

产物在 `build/`：`ground_segmentation_node`、`pointcloud_replay`、`ground_sink`。

## 运行

离线回放（不需要雷达，一条命令）：

```bash
dora run dataflow/ground_segmentation_s1.yml    # 平地 + 近距目标
dora run dataflow/ground_segmentation_s2.yml    # 平地 + 8~40 m 多目标
dora run dataflow/ground_segmentation_s3.yml    # 8° 上坡 + 坡面目标
dora run dataflow/ground_segmentation_s4.yml    # 10° 下坡 + 坡面目标
```

`ground_sink` 会在数据流内校验划分完整性、地面平面一致性、抽查点与时延，最后打印
`RESULT: PASS|FAIL`，并把逐帧记录写到 `dataflow/sink_output/<场景>/frames.jsonl`。

真实雷达接入时把 `lidar_driver` 的 `pointcloud` 接到本节点的 `pointcloud` 输入即可，
编排示例见 [`dora-node.yml`](dora-node.yml) 的 `example`。

## 配置

[`config/ground_segmentation.json`](config/ground_segmentation.json)，
逐项说明见 [docs/interface.md](docs/interface.md#5-配置项)。默认值与 Patchwork++ 构造函数里的
硬编码值一致，不写配置时行为与上游实现相同；主要项：`sensor_height`（1.723 m）、
`th_dist`（0.125 m）、`th_seeds`（0.3 m）、`num_iter`（3）、`num_min_pts`（10）、
`enable_RNR/RVPF/TGR`（均开）。

## Tests

```bash
# 核心回归测试（不需要 dora SDK；空跑约 1 s）
cmake -S . -B build_dev -DCMAKE_BUILD_TYPE=Release -DBUILD_DORA_NODE=OFF -DBUILD_DEV_TESTS=ON
cmake --build build_dev --parallel && ctest --test-dir build_dev --output-on-failure

# 验收：构建 + 4 组 dora 场景 + 校验
DORA_ROOT=<dora-sdk> ./tests/run_dora.sh
```

`unit-tests/` 是与 dora 无关的核心回归测试（远区阈值表越界、单样本标定两项），
在 `_GLIBCXX_ASSERTIONS` 下编译，dora-hub 的 `cmake-nodes` CI 会跑这一部分；
节点行为的验收仍是上面 dora 上的 4 组场景。

实测记录（命令、日志、逐帧点数与时延、坡面抽查表）见 [tests/run-log.md](tests/run-log.md)；
测试口径与已知限制见 [tests/README.md](tests/README.md)。4 组场景在 dora 上全部 `RESULT: PASS`，
处理时延平均 6.9~15.7 ms/帧（单帧最大 17.1 ms，39330~43979 点，Release，Windows 11 笔记本实测，
随 CPU 占用波动）。
