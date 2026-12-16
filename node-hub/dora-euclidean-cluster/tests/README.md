# 测试与运行记录（dora 上执行）

本目录是该节点的唯一验收材料：**全部在 dora 上执行**。没有 Python 离线脚本，也没有
“脱离 dora 的离线验收”——构建节点需要 dora C node API，运行与校验用 `dora run` 拉起数据流。

## 内容

| 路径 | 说明 |
| --- | --- |
| `scenarios/*.pcd` | 3 组离线雷达输入（PCD v0.7 ascii，字段 `x y z intensity`） |
| `run_dora.sh` | 验收脚本：构建 → 逐个 `dora run` 3 个正向 dataflow + 1 个负向 dataflow → 检查 `RESULT: PASS` / `RESULT: FAIL` 与 `objects.jsonl` |
| `run_dora.ps1` | 同上，Windows / PowerShell 版 |
| `run-log.md` | 最近一次 dora 运行记录（命令、日志摘要、输出内容） |
| `logs/` | `dora run` 的完整日志（运行时生成，不入库） |

`scenarios/` 下的点云是合成数据：目标轮廓 z = 0.1 m、内部 z = 0.5 m、`intensity = 0`，
与真实激光打到墙面/车体时的分布一致。

## 场景与期望值

期望值写在每个 dataflow 的 `object_sink` args 里，由 sink 节点在 dora 数据流内断言。

| 场景 | dataflow | 输入点数 | 目标帧数 | 云帧数 | 每帧目标数 | 每帧簇内点数 | 覆盖点 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `scenario_01_single_near` | `dataflow/euclidean_cluster_s1.yml` | 231 | 3 | 3 | 1 | 231 | 单目标、近距离（5 m） |
| `scenario_02_multi_range` | `dataflow/euclidean_cluster_s2.yml` | 501 | 3 | 3 | 3 | 501 | 多目标、6 / 14 / 25 m 不同距离与方位 |
| `scenario_03_sparse_and_filter` | `dataflow/euclidean_cluster_s3.yml` | 916 | 3 | 3 | 1 | 906 | 30 m 稀疏目标；32 m² 大目标被面积过滤、7 点小簇被最小点数丢弃、高处/超距/孤立噪声被过滤 |
| 负向：丢一帧云 | `dataflow/euclidean_cluster_drop_cloud.yml` | 231 | 2 | 2（期望 3） | 1 | 231 | 回放 `loops=2`，sink 的 `cloud frames == 3` 必须失败 |

`clustered_pointcloud` 只包含通过过滤的簇，所以场景 3 的 916 点输入对应 906 点输出。
负向场景里目标帧期望写成 2（与实际一致），这样唯一的失败项就是云帧数，能证明失败
确实来自 `--expect-cloud-frames` 而不是目标帧数。

## 运行

```bash
# 1. dora CLI（任选其一）
pip install dora-rs-cli==1.2.0        # manylinux_2_28 wheel，glibc >= 2.28
dora --version

# 2. dora C node API：include/node_api.h + lib/libdora_node_api_c.a
#    放到 dora-euclidean-cluster/third_party/dora/，或设置 DORA_ROOT

# 3. 一条命令跑完 3 组正向 + 1 组负向场景（构建 + 4 次 dora run + 校验）
cd node-hub/dora-euclidean-cluster
DORA_ROOT=/path/to/dora-sdk ./tests/run_dora.sh
```

Windows（PowerShell，与上面等价）：

```powershell
cd node-hub\dora-euclidean-cluster
.\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk
```

手工逐个跑（`dora run` 会把节点 stdout 打印到终端，含 `RESULT: PASS`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=/path/to/dora-sdk
cmake --build build --parallel
dora run dataflow/euclidean_cluster_s2.yml
cat dataflow/sink_output/s2/objects.jsonl     # 3 行，每行 3 个目标
```

`dora run` 以数据流文件所在目录（`dataflow/`）为节点工作目录，因此 yml 里的相对路径
以 `dataflow/` 为基准：节点可执行文件是 `../build/*`，配置是 `../config/euclidean_cluster.json`，
回放输入是 `../tests/scenarios/*.pcd`，输出落在 `dataflow/sink_output/<s>/`。

## 校验内容

| # | 校验 | 位置 |
| ---: | --- | --- |
| 1 | `dora run` 退出码为 0（负向场景必须非 0） | `run_dora.sh` / `run_dora.ps1` |
| 2 | 目标帧数、每帧目标数、云帧数、每帧簇内点数符合期望，且簇点云每帧都能解码 | `object_sink` 节点内，打印 `RESULT: PASS` / `RESULT: FAIL` |
| 3 | `dataflow/sink_output/<s>/objects.jsonl` 行数 = 帧数，且每行是合法 `LidarRawObject` | `object_sink` 解析 JSON 后逐行落盘；脚本检查行数 |
| 4 | 少一帧云时 sink 必须失败（`FAIL cloud frames == 3`） | `euclidean_cluster_drop_cloud.yml` + 脚本内断言 |

任意一项不满足，脚本以非 0 退出。

## 验收项对照

| 验收要求 | 实现位置 |
| --- | --- |
| 聚类距离、最小/最大点数可配置 | `config/euclidean_cluster.json`：`polar_range_size` / `polar_angle_deg` / `max_range` 与 `min_cluster_points` / `max_cluster_points`；默认 11 点与“不限制”来自原始实现 |
| 不少于 3 组场景输出点簇 | `scenarios/` 3 组 PCD + `dataflow/euclidean_cluster_s{1,2,3}.yml`，记录见 `run-log.md` |
| 可在 Dora 数据流中独立运行 + 可运行编排示例 | `dataflow/euclidean_cluster_s{1,2,3}.yml`（回放源 → 聚类 → sink），`dora run` 一条命令跑通 |
| 声明数据结构、坐标系、物理单位与版本 | `../docs/interface.md`、`config/euclidean_cluster.json`、JSON 内 `version` |
| 附测试与运行记录 | 本目录：`run_dora.sh` / `run_dora.ps1` + `run-log.md` |
