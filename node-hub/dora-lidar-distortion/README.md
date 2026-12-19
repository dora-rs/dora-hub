# dora-lidar-distortion

使用逐点时间和 IMU 角速度，将 XYZI 点云旋转补偿到扫描起点的雷达系。

## 行为与限制

v1 采用右手系、列向量、主动旋转。令 `R_L_I` 将 IMU 向量映射到雷达系。
把机体系角速度变换为 `w_L = R_L_I w_I`。在相邻采样时刻之间线性插值，
从扫描起点的单位姿态开始，按下式右乘并归一化双精度四元数。

```text
R(b) = R(a) Exp_SO3((w_L(a) + w_L(b)) / 2 * (b-a) * 1e-9)
R(t) = R_W_L(t0)^T R_W_L(t)
p_start[i] = R(t0 + offset_ns[i]) p_raw[i]
```

时间先以整数纳秒相减。在起止点和内部 IMU 时刻建立前缀旋转，二分查找点所在区间，
精确命中复用结果，其余只积分剩余部分。窗口含 M 个样本、N 个点，计算为 O(M + N log M)。
旋转方向自检为绕 +Z 转 90°/s，100 ms 的观测 (9.8768834, −1.5643447, 0) m 应恢复到 (10, 0, 0) m。

仅处理旋转。假定时间同步和安装旋转已标定，不估计平移、杆臂位移、零偏、时钟偏移或完整 LIO 轨迹。
快速变轴时梯形积分有离散化误差。单位外参只适用于确知同轴的场景。

## 输入

三路必接，共用时基。元数据 Header 包含正 Int64 Unix 纳秒 `stamp_ns`、
非负 Int64 `header_seq`、非空字符串 `source` 和 `frame_id`（各最多 256 字节）、
字符串 `validity`。只有 `ok` 可用，其他状态报告并保留可选字符串 `reason`。
原始点云与逐点时间严格按原始 `(source, frame_id, stamp_ns, header_seq)` 关联。

| 端口 | Arrow 布局与语义 |
| --- | --- |
| cloud | `std/media/v1/PointCloud[fields=xyzi]`。一行有效 Struct，非空字段 points 为 LargeBinary、width 和 height 为 UInt32。N = width × height。每点 16 字节，小端 Float32 XYZ（米）和强度。时间为扫描起点 t0，帧尾时间须由发送端先转换。 |
| point_time | 无 null 的 Int64[N]。元数据 `point_time_version` 为 Int64 的 1。与点序一一对应的真实采集偏移（纳秒），允许乱序、重复。范围为 0 至 MAX_SCAN_MS × 10⁶，且相加不溢出。不得从点序、强度、到达时间或帧率推算。 |
| imu | 每次一个无 null 的 UInt8[48]。小端 Float64 的角速度 xyz（rad/s，字节 0/8/16）和线加速度 xyz（m/s²，24/32/40）。使用样本采集时刻，忽略加速度，拒绝非有限角速度。 |

非空帧需要 IMU 覆盖闭区间 [t0, t0 + max(offset_ns)]。两端须精确命中或分别有两侧样本。
每个用到的原始相邻间隔都不能超过上限，不外推。空云必须为 N=0 的单行 Struct 并配显式空时间数组，
不需要 IMU 样本。零行 Struct 无效。

## 输出和故障处理

- `cloud` 沿用输入三字段结构，保留起始时间、雷达系、宽高、点序和强度原始位。
  非有限 XYZ 的整条记录原样保留并计入 `invalid_xyz`，有效点超出 Float32 表示范围则拒绝该帧。
  元数据附 `distortion_version=1`、`distortion_reference=start`、`original_source`、
  `original_header_seq` 和 `imu_source`（空云为空字符串）。已带补偿标志的输入报 `already_corrected`。
- `diag` 为 UInt8 数组承载的 UTF-8 JSON，`version=1`，独立 Header 用当前 Unix 纳秒和 `frame_id=none`。
  两个输出的 `source=dora-lidar-distortion`、`validity=ok`，序号各自从零递增。
  JSON 的 `code`、`reason` 和原始键标识事件。含 `end_ns`、`imu_left_ns`、`imu_right_ns`、
  `core_ns`、`processing_ns`、`wait_ns`、`imu_wait_ns`、`timeout` 及累计 `timeouts`、
  `success`、`rejected`、各事件 `counts` 和缓存 `pending/samples/bytes`。
  `rejected` 统计拒绝事件（含坏 IMU 和孤儿），不含重复、迟到及正常样本淘汰。
  每帧成功发 `ok`，异常按事件报告，每隔 `DIAG_EVERY_MS` 发 `periodic`。
  确认 `AllInputsClosed` 后结算剩余帧并发一次 `summary`。
- 按单调时钟从首个帧分量开始等待，可先发时间。缺接线启动失败。到期或关闭报
  `missing_point_time`、`orphan_point_time`、`imu_not_covered` 或 `imu_gap`。
  错误类型、长度、版本、范围或 null 报 `bad_point_time` 或 `bad_cloud`，质量异常报 `invalid_quality`。
  错误写 stderr 并发诊断，拒绝的帧无点云输出。SDK 或发送失败非零退出。
- 先按原期限结算到期键。对完整键仍待决的帧，分别保留 cloud 与 point_time 首个有效分量。
  同端口重发（含畸形载荷、错误版本、异常质量、超预算等）报 `duplicate_input`，
  不改首达时间、配对时间或缓存计费。另一端口首次输入非法仍拒绝该帧。
  键不完整时仅报告输入错误。已决键报 `late_or_duplicate`。同时间 IMU 以首值为准，冲突报 `imu_conflict`。
  最近 4096 个已决键抑制迟到和重发，超出历史后须上游避免重放。IMU 按时间排序并复用帧边界，
  会话锁定首个合法 IMU 来源和配置的坐标系。收到 NodeRestarted 或 Reload 后拒绝待决键并清空历史和样本。
  无重启通知时上游须保证会话隔离，切换 IMU 源时重启节点。
- 队列满拒收新键或超预算分量，报告 `queue_frames` 或 `queue_bytes`。
  样本数或字节容量不足时，正常替换最旧 IMU 只递增 `counts.imu_evicted`，不逐条发诊断或写 stderr。
  周期诊断和末次汇总均含自节点进程启动以来的计数，清空会话不清零。过旧样本拒收仍报 `imu_capacity`。
  字节预算计入点字节、时间向量、待决键字符串与两项整数、每个 IMU 的时间与角速度。
  容器开销、固定上限的已决历史、SDK 消息及计算临时空间另计。

### 收尾

节点和示例校验器从首次 Stop 开始按单调时钟最多等待 250 ms，继续读取 SDK 已缓冲的输入。
重复 Stop 不续期，单路 InputClosed、Empty 和 Timeout 不代表全流关闭。帧自身的 WAIT_MS 继续生效。
预算用尽仍未确认关闭时，节点报告 `drain_timeout` 和 `pending`，放弃未决帧并以非零状态退出，
不将这些帧推断为缺失时间，不发成功汇总。校验器排空超时同样失败。
同步解码、计算、发送占用收尾预算，正在执行的调用无法抢占，最后的诊断发送和进程退出也需要时间，
因此 250 ms 是接收排空预算，不能保证进程在该时限内退出。

## 环境变量

| 变量 | 默认值 | 范围及含义 |
| --- | --- | --- |
| LIDAR_FRAME | 必填 | 雷达系名称，1–256 字节，不含空格和控制字符 |
| IMU_FRAME | 必填 | IMU 系名称，同上 |
| Q_LIDAR_FROM_IMU_XYZW | 必填 | 逗号分隔的有限 x,y,z,w，平方范数与 1 之差 ≤ 1e-5 |
| MAX_SCAN_MS | 200 | 最大偏移，1–60000 ms |
| MAX_IMU_GAP_MS | 20 | 最大相邻间隔，1–60000 ms |
| WAIT_MS | 200 | 等待上限，1–60000 ms |
| DIAG_EVERY_MS | 1000 | 周期统计，1–60000 ms |
| QUEUE_FRAMES | 8 | 待决键数，1–4096 |
| MAX_IMU_SAMPLES | 4096 | 样本数，1–1000000 |
| QUEUE_BYTES | 67108864 | 排队数据字节，1–2147483648 |

数值上限参数均为十进制正整数字符串。完整扫描应留够窗口和两侧 IMU 的容量。

## 构建与接线

Linux x86_64，CMake ≥ 3.16，C++17（已验证 GCC 11）。
在节点目录运行以下命令。核心单独构建无需第三方库。

```bash
cmake -S . -B build/core-only -DCMAKE_BUILD_TYPE=Release -DDISTORTION_BUILD_NODE=OFF
cmake --build build/core-only --parallel 2
ctest --test-dir build/core-only --output-on-failure
```

完整构建使用 [Dora 1.2.0 CLI 和官方 C++ SDK](https://github.com/dora-rs/dora/releases/tag/v1.2.0)、
Arrow C++ 18.0.0 和 nlohmann_json。将 SDK 解压至含 include、lib、src 的目录并导出
`DORA_CPP_ROOT`，依赖安装在自定义路径时设置 `CMAKE_PREFIX_PATH` 或 `Arrow_DIR`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
dora validate --node-manifest dora-node.yml
```

与节点目录同级路径基准的接线片段如下，假设合成源名为 source。

```yaml
  - id: distortion
    path: build/dora-lidar-distortion
    build: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 2
    inputs:
      cloud: {source: source/cloud, queue_policy: backpressure}
      point_time: {source: source/point_time, queue_policy: backpressure}
      imu: {source: source/imu, queue_policy: backpressure}
    outputs: [cloud, diag]
    env:
      LIDAR_FRAME: rslidar
      IMU_FRAME: imu_link
      Q_LIDAR_FROM_IMU_XYZW: "0,0,0,1"
```

参见[可运行的独立示例](../../examples/dora-lidar-distortion/README.md)和校验、绘图、性能复测说明。
