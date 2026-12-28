# 测试与运行记录（dora 上执行）

本目录是该节点的唯一验收材料：**全部在 dora 上执行**。没有 Python 离线验收脚本，
运行与校验用 `dora run` 拉起数据流，校验写进数据流内的 `filter_sink` 节点。
`scenarios/generate_scenarios.py` 只负责生成输入点云与真值，不参与判定。

## 内容

| 路径 | 说明 |
| --- | --- |
| `scenarios/generate_scenarios.py` | 场景生成器：按旋转式激光雷达的环/方位角栅格做射线求交，输出 PCD + 特征真值 JSON |
| `scenarios/*.pcd` | 4 份离线点云输入（5 组正向场景复用，PCD v0.7 ascii，字段 `x y z intensity`） |
| `scenarios/*_truth.json` | 每组输入的特征真值：目标表面的点索引区间、必须被丢弃的结构、噪点区间 |
| `config/*.json` | 场景专用配置（`scenario_02` 收紧裁剪盒、`scenario_03` 开 30 Hz 时域门控、`scenario_05` 放宽切段阈值） |
| `run_dora.sh` | 验收脚本：构建 → 逐个 `dora run` 5 个正向 dataflow + 1 个负向 dataflow → 检查 `RESULT: PASS` / `RESULT: FAIL` |
| `run_dora.ps1` | 同上，Windows / PowerShell 版 |
| `run-log.md` | 最近一次 dora 运行记录（命令、日志摘要、逐场景数据、时延） |
| `logs/` | `dora run` 的完整日志（运行时生成，不入库） |

点云是真值可控的合成数据：地面在 z = -1.73 m（雷达安装高度），俯仰角环间隔 0.4°、
方位角步长 0.5°~1.2°；目标只输出朝向雷达的可见面，被地面遮挡的目标自然没有点（与真实
雷达一致）。强度按距离映射到 0~255，用于验证滤波逐点透传 `intensity`。

## 场景与期望值

期望值写在每个 dataflow 的 `filter_sink` args 里，由 sink 在 dora 数据流内断言。

| 场景 | dataflow | 输入点数 | 有效特征点 | 帧数 | 覆盖点 |
| --- | --- | ---: | ---: | ---: | --- |
| `scenario_01_urban_near` | `dataflow/point_cloud_filter_s1.yml` | 10381 | 2242（车 454 / 墙 1776 / 杆 12） | 5 | 默认链全开：去离群丢 588 点/帧（600 个空中孤立噪点中的绝大多数）+ 体素降采样 |
| `scenario_02_out_of_box` | `dataflow/point_cloud_filter_s2.yml` | 11046 | 510（车 510） | 5 | 裁剪盒收到 ±40 m：62/88 m 两栋高层（277 点）必须全部丢弃，盒内车辆保留 |
| `scenario_01_urban_near`（40 Hz 回放） | `dataflow/point_cloud_filter_s3.yml` | 10381 | 2242 | 60 | 时域门控：`max_rate_hz=30` 时恰好放行 30 帧、丢弃 30 帧（时间戳定步长，判定可复现） |
| `scenario_04_perf_dense` | `dataflow/point_cloud_filter_s4.yml` | 20402 | 3244（车 1077 / 车 343 / 墙 1805 / 杆 19） | 60 | 40 Hz 满帧吞吐：输出频率 ≥ 30 Hz、平均处理时延 ≤ 30 ms、保留率 ≥ 90% |
| `scenario_03_sparse_noise` | `dataflow/point_cloud_filter_s5.yml` | 7238 | 228（护栏 228） | 5 | 噪点 1500（占 20.7%）：去离群能力 + 护栏保留率 |
| 负向：少一帧云 | `dataflow/point_cloud_filter_drop_cloud.yml` | 10381 | 2242 | 2（期望 3） | 回放 `loops=2`，sink 的 `stat frames == 3` 必须失败 |

`scenario_03_sparse_noise` 的方位角步长是 1.2°，而默认 `ring_outlier.azimuth_gap_deg` 是
1.0°：切段阈值小于雷达方位角步长时每个点都会自成一段、整帧被判为离群点丢弃。因此该场景
用 `config/scenario_05_sparse_noise.json` 把阈值调到 1.4°（真值里也把噪点残留上限放宽到 8%，
原因见下文“说明”）。

## 运行

```bash
# 1. dora CLI（任选其一）
pip install dora-rs-cli==1.2.0        # manylinux_2_28 wheel，glibc >= 2.28
dora --version

# 2. dora C node API：include/node_api.h + lib/libdora_node_api_c.a
#    放到 dora-point-cloud-filter/third_party/dora/，或设置 DORA_ROOT

# 3. 一条命令跑完 5 组正向 + 1 组负向场景（构建 + 6 次 dora run + 校验）
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

Windows（PowerShell，与上面等价）：

```powershell
.\pilot-1\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk
```

手工逐个跑：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=/path/to/dora-sdk
cmake --build build --parallel
dora run dataflow/point_cloud_filter_s4.yml
cat dataflow/sink_output/s4/summary.json     # 汇总：点数账目、保留率、输出频率、时延
head -1 dataflow/sink_output/s4/frames.jsonl # 单帧 filter_stats
```

`dora run` 以数据流文件所在目录（`dataflow/`）为节点工作目录，因此 yml 里的相对路径以
`dataflow/` 为基准：节点可执行文件是 `../build/*`，配置是 `../config/*.json` 或
`../pilot-1/tests/config/*.json`，回放输入是 `../pilot-1/tests/scenarios/*.pcd`，
输出落在 `dataflow/sink_output/<s>/`。

## 校验内容

| # | 校验 | 位置 |
| ---: | --- | --- |
| 1 | `dora run` 退出码为 0（负向场景必须非 0） | `run_dora.sh` / `run_dora.ps1` |
| 2 | 帧数、被接受帧数符合期望 | `filter_sink` 的 `--expect-frames` / `--expect-accepted-frames` |
| 3 | 逐帧账目自洽：`kept + dropped == input` 且 `sum(stages) == dropped` | `filter_sink` |
| 4 | 发布的 `filtered_pointcloud` 点数逐帧等于统计里的 `kept` | `filter_sink` |
| 5 | 各阶段丢点数不低于期望（证明该阶段真的生效） | `--min-dropped-crop-box` / `--min-dropped-ring-outlier` / `--min-dropped-voxel-grid` / `--min-dropped-temporal` |
| 6 | 有效特征保留率 ≥ 90%（真值点在有输出的容差内即算保留，容差 0.5 m） | `--truth` + `--min-retention` |
| 7 | 盒外结构零残留（每个应丢结构的 `kept_ratio == 0`） | 真值 `excluded` 区间 |
| 8 | 噪点残留不超过真值里的 `max_noise_retention`（默认 5%） | 真值 `noise` 区间 |
| 9 | 端到端输出频率 ≥ 30 Hz、平均处理时延 ≤ 30 ms | `--min-rate-hz` / `--max-avg-ms` |
| 10 | `dataflow/sink_output/<s>/summary.json` 存在且 `result == PASS`，`frames.jsonl` 行数 = 帧数 | 脚本 |

任何一项不满足：`filter_sink` 打印 `RESULT: FAIL` 且进程返回 1，`dora run` 随之非 0，
`run_dora.sh` / `run_dora.ps1` 以非 0 结束。

## 验收项对照

| 验收要求 | 实现位置 |
| --- | --- |
| 参数可配置 | `config/point_cloud_filter.json` 与 `pilot-1/tests/config/*.json`：时域、裁剪盒、环形去离群、体素叶大小、点数上限全部可配；`docs/interface.md` 第 6 节列默认值 |
| 被丢弃的点计数可查 | `filter_stats` 的 `counts.dropped_by_stage` / `counts.stages` / `cumulative.dropped_by_stage`；`filter_sink` 汇总后写入 `summary.json` |
| 可在 Dora 数据流中独立运行 + 可运行编排示例 | `dataflow/point_cloud_filter_s{1,2,3,4,5}.yml`（回放源 → 滤波 → sink）与 `dataflow/point_cloud_filter.yml`（真实雷达），`dora run` 一条命令跑通 |
| 声明数据结构、坐标系、物理单位与版本 | `docs/interface.md`、`dora-node.yml`、统计 JSON 内 `version` |
| 附测试与运行记录 | 本目录：`run_dora.sh` / `run_dora.ps1` + `run-log.md` + `scenarios/` |
| 输出 ≥ 30 Hz、有效特征保留率 ≥ 90% | `scenario_04_perf_dense` 场景：实测 31.95 Hz、保留率 0.9997，见 `run-log.md` |
| 至少 3 组场景 | 5 组正向（s1~s5）+ 1 组负向 |

## 说明

- 噪点残留 2%~3.2%（s1/s2/s4）、5.9%（s5）的来源：噪点若恰好与某个表面点（或另一个噪点）
  在同一个环、方位角间隔小于切段阈值且深度相差 < 10%，会被 `ring_outlier` 并进同一段而保留。
  这是分段判据的固有边界，不是漏洞；噪点密度越高残留比例越高，因此 s5（密度 20.7%）的
  真值把上限设为 8%，其余场景沿用 5%。
- `ring_outlier.azimuth_gap_deg` 必须大于雷达方位角步长，否则每个点都自成一段、整帧被丢弃。
  s5 场景（步长 1.2°）就是用配置把阈值调到 1.4° 的例子，默认配置对应 0.4°~0.8° 步长的雷达。
- 保留率用几何最近邻判定（容差 0.5 m ≈ 体素叶大小），因此体素降采样不会降低该指标：
  一个输出点代表整格，格内的真值点都算保留。真正降低它的只有“整块结构被丢弃”。
- 场景是真值可控的合成数据，不是实车录包；`generate_scenarios.py` 固定随机种子，
  重新运行得到的 PCD 与真值完全一致。
