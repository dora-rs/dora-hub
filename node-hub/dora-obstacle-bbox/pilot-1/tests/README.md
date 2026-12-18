# 测试与运行记录（dora 上执行）

本目录是 O-10 障碍物包围盒节点的唯一验收材料，**全部在 dora 上执行**：构建节点需要
dora C node API，运行与校验用 `dora run` 拉起数据流，没有“脱离 dora 的离线验收”。

整个目录是独立子树：验收材料全部集中在这里，节点其余部分与本目录无关；`logs/` 是
`dora run` 的运行时输出，不入库。

## 内容

| 路径 | 说明 |
| --- | --- |
| `scenarios/scenario_0*.txt` | 4 组离线点簇输入，每行 `x y z cluster`（米 / 米 / 米 / 簇编号） |
| `scenarios/generate_scenarios.py` | 场景生成脚本（确定性；只采样朝向传感器的立面，间距随距离增大） |
| `run_dora.sh` | 验收脚本：校验 manifest/dataflow → 构建 → 4 个正向 dataflow → 1 个负向 dataflow |
| `run_dora.ps1` | 同上，Windows / PowerShell 版 |
| `run-log.md` | 最近一次 dora 运行记录（环境、命令、日志摘要、逐场景真值对比、时延） |
| `logs/` | `dora run` 的完整日志（运行时生成，不入库） |

点云是合成的：每个目标只采样**朝向传感器**（原点）的立面，模拟单帧雷达打到车体/墙面
上的分布；采样间距随距离线性增大（等价固定角分辨率），所以远目标天然稀疏。这样得到的
点簇与真实单帧观测一样是“半包围”的，而不是理想全表面点云。

重新生成场景（会覆盖 `scenarios/*.txt`，内容确定）：

```bash
python3 pilot-1/tests/scenarios/generate_scenarios.py
```

## 场景与期望值

期望值写在每个 dataflow 的 `obstacle_sink` args 里，由 sink 在 dora 数据流内断言。

| 场景 | dataflow | 输入点数 | 簇数 | 帧数 | 障碍物/帧 | 覆盖点 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `scenario_01_single_car` | `dataflow/obstacle_bbox_s1.yml` | 2232 | 1 | 3 | 1 | 单目标近距离、yaw 30° |
| `scenario_02_multi_obstacles` | `dataflow/obstacle_bbox_s2.yml` | 4719 | 4 | 3 | 4 | 车 12 m / 车 20 m（yaw 60°）/ 行人 / 墙面，尺寸与朝向差异大 |
| `scenario_03_sparse_and_filter` | `dataflow/obstacle_bbox_s3.yml` | 5010 | 4 | 3 | 2 | 49.2 m 稀疏目标（`sparse`+`truncated`）；20 m 超大簇按 `max_length` 过滤；6 点噪声按 `min_cluster_points` 过滤 |
| `scenario_04_dense_clutter` | `dataflow/obstacle_bbox_s4.yml` | 4102 | 4 | 3 | 4 | 两台车（45°/65°）、正对立面的箱体（`thin`）、方截面立杆 |
| 负向：yaw 期望值写错 | `dataflow/obstacle_bbox_negative.yml` | 2232 | 1 | 2 | 1 | 把 s1 的 30° 写成 0°，sink 必须 `RESULT: FAIL`、`dora run` 退出码非 0 |

## 运行

```bash
# 1. dora CLI
pip install dora-rs-cli==1.2.0
dora --version

# 2. dora C node API：include/node_api.h + lib/libdora_node_api_c.a
#    放到 third_party/dora/，或用 DORA_ROOT 指定

# 3. 一条命令跑完 4 组正向 + 1 组负向（校验 + 构建 + 5 次 dora run）
cd node-hub/dora-obstacle-bbox
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

Windows（PowerShell，与上面等价；本机 MinGW 链接差异见 `run-log.md`）：

```powershell
cd node-hub/dora-obstacle-bbox
.\pilot-1\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk -DoraBin E:\path\to\dora.exe
```

手工逐个跑（`dora run` 会把节点 stdout 打印到终端，含 `RESULT: PASS`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=/path/to/dora-sdk
cmake --build build --parallel
dora run dataflow/obstacle_bbox_s2.yml
cat dataflow/sink_output/s2/obstacle_list.jsonl     # 3 行，每行 4 个障碍物
```

## 校验内容

| # | 校验 | 位置 |
| ---: | --- | --- |
| 1 | `dora validate --node-manifest dora-node.yml` 与 5 个 dataflow 的 `dora validate` 通过 | `run_dora.sh` / `run_dora.ps1` |
| 2 | `dora run` 退出码为 0（负向场景必须非 0） | 脚本 |
| 3 | 帧数、每帧障碍物数量符合期望 | `obstacle_sink`（`--expect-frames` / `--expect-obstacles`） |
| 4 | 逐目标位置 / 长宽高 / yaw / 质量状态符合真值（容差可全局或逐目标给） | `obstacle_sink`（`--expect-obstacle`） |
| 5 | 过滤计数与质量标识计数符合期望 | `obstacle_sink`（`--expect-filtered-small/-size`、`--expect-sparse/-truncated/-thin`） |
| 6 | JSON 字段完整性：`version`/`schema`/`units`/`header`/`count`、逐障碍物必需字段、`shape`、`id` 与 `cluster_id` 一致 | `obstacle_sink` 的 `checkStructure()` |
| 7 | 几何自洽：四元数为只绕 z 的单位四元数、与 `pose.yaw` 一致、`|yaw| <= pi/2`、`footprint` 与 `dimensions + pose` 一致、`bbox_corners` 与 `footprint`/`z` 范围一致、`radius` 等于半对角线 | 同上 |
| 8 | `quality` 一致性：`fill_ratio`/`score` ∈ [0,1]、`flags` 为字符串数组、`status` 与 flags 一致 | 同上 |
| 9 | `obb_ms` 平均值不超过阈值（默认 100 ms，只挡数量级异常） | `obstacle_sink`（`--max-avg-ms`） |
| 10 | `obstacle_list.jsonl` 行数 = 帧数且每行是合法 JSON | sink 解析后逐行落盘；脚本检查行数 |

任意一项不满足，脚本以非 0 退出。

## 验收项对照

| 验收要求 | 实现位置 |
| --- | --- |
| 障碍物列表字段完整：尺寸、位姿、坐标系、质量标识 | `docs/interface.md` §4；`obstacle_sink` 的 `checkStructure()` 逐字段断言 |
| 不少于 3 组场景输出 | 4 组 `scenarios/*.txt` + `dataflow/obstacle_bbox_s{1,2,3,4}.yml`，记录见 `run-log.md` |
| DWA 与 dora-moveit2 可直接订阅 | `ObstacleList` 的 `pose`/`dimensions`/`footprint`/`radius` 按两者需求落地，映射见 `docs/interface.md` §5；**未与真实节点联调**，边界已注明 |
| 可在 Dora 数据流中独立运行 + 可运行编排示例 | `dataflow/obstacle_bbox_s{1,2,3,4}.yml`（回放 → 包围盒 → sink）、`dataflow/obstacle_bbox.yml`（与 euclidean_cluster 串联） |
| 声明数据结构、坐标系、物理单位与版本 | `docs/interface.md`、`config/obstacle_bbox.json`、JSON 内 `version`/`schema`/`units` |
| 附测试与运行记录 | 本目录：`run_dora.sh` / `run_dora.ps1` + `run-log.md` |
