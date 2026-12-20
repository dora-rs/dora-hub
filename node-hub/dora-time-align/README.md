# dora-time-align

按采集时间对齐点云、图像和 IMU 数据。

从 `cloud`、`image`、`imu` 接入任意两路或三路，在 `outputs` 声明对应的同名端口及 `diag`，并令 `REFERENCE` 指向已接入的流。每条合规参考消息决定一组。接收端使用 `set_seq` 关联各端口事件，并在读取载荷之前检查 `present`。

## 输入和同名输出

| 端口 | Arrow 布局 |
| --- | --- |
| `cloud` | `std/media/v1/PointCloud[fields=xyzi]`。含单行有效记录的 Struct，`points` 为 LargeBinary，`width`、`height` 为 UInt32，三个字段值均非空。每点包含四个小端 Float32，依次为米制 X、Y、Z 和强度。字节数必须为宽 × 高 × 16。一行且点数据为零字节表示真实空点云。 |
| `image` | 无空值的一维 UInt8 数组。Int64 元数据 `width`、`height` 均为正值，`encoding` 为 `rgb8` 或 `bgr8`，字节数为宽 × 高 × 3。原通道顺序和相机扩展元数据随输出传递。 |
| `imu` | 本节点 v1 约定。无空值的一维 UInt8 数组，总长 48 字节，偏移 0、8、16 为角速度 x/y/z（rad/s），偏移 24、32、40 为线加速度 x/y/z（m/s²），均为小端 IEEE 754 Float64。时间在 Header 中。 |

真实成员保留逻辑切片、载荷字节及扩展元数据。点云按名称读入三个字段，输出时统一为 `points`、`width`、`height` 顺序和字段 Schema。重排共享原有子数组缓冲。图像、IMU 和诊断端口在清单中采用描述字段。点云占位为零行同布局 Struct，图像和 IMU 占位为零长度 UInt8，缺席坐标系为 `none`。点云数值中的 NaN、Inf 和强度位模式保持原样。

### Header 与时间域

输入要求 Dora Metadata 中有正 Int64 `stamp_ns`（Unix 纳秒）、非空 `frame_id` 和 `source`、非负 Int64 `header_seq` 及 `validity`。接受 `ok`、`missing`、`unpaired`、`stale`、`low_confidence`、`rejected`。降级状态要求非空 `reason`。可选的 `child_frame` 为字符串。带 `present=false` 的上游占位直接记录为无实有输入。

采集端与节点必须共享 Unix 时间基准。输入时拒绝晚于当前 Unix 时间的样本，计入 `future_stamp`。若校时回拨使缓存成员在决定时处于未来，保留其载荷并记录 `clock_rollback` 和 `rejected`。等待期限和统计周期由单调时钟驱动。普通时间或序号回退按乱序处理。收到 SDK 的上游失败事件时，用故障前已有缓存先结清旧组，随后清空受影响输入的缓存，拒收这些端口的后续数据直至重启。收到重启事件时先结清已待决的旧组，再清空该上游的缓存和会话状态。参考流重启时清空全部缓存。SDK 会优先派发控制事件且 C++ 消息没有会话 ID。受影响端口只接受采集时间严格晚于本节点收到重启事件时刻的帧。因此使用同一稳定 Unix 时间基准可以拒绝旧会话尾部帧，也可能舍弃重启通知之前已产生的新帧。时钟跳变或 SDK 未提供事件时，无法仅靠采集时间可靠识别会话。

每组使用递增的 Int64 `set_seq`，每个输出端口独立递增 Int64 `header_seq`。组 `stamp_ns` 取全部实有成员的最小采集时间，`source` 排序去重后用 `+` 连接。组内共享 `ref_stamp_ns`、`validity` 和降级 `reason`。实有成员保留 `frame_id`、可选 `child_frame`，并提供 `input_stamp_ns`、`input_source`、`input_header_seq`、`input_validity`、原有的 `input_reason` 及有符号 `dt_ns = input_stamp_ns - ref_stamp_ns`。正常组省略组 `reason`。组字段和成员派生字段由节点重新生成。

## 配对与缓存

参考消息按到达顺序结算。等待期间辅助消息可乱序进入缓存。截止瞬间到达的事件进入下一轮判定，已到期组先结算。零等待仅查已有缓存。在闭区间 ±WINDOW_MS 内，按绝对偏差、较早采集时间、较小输入序号、先到先得的顺序选一条。唯一模式消费选中的辅助样本实例。关闭唯一模式时，同一实例可用于多组，每次独立生成输出元数据。重发会作为新输入实例处理。

接线流从未收到数据事件时为 `missing`。收到过数据但无命中时为 `unpaired`，原因记录最近的坏输入、上游占位或缺少窗口内候选。先选最近邻，再依据组决定时刻检查真实成员的年龄。年龄等于上限时有效，严格超过时为 `stale`，真实载荷照常输出。主状态按 `missing`、`unpaired`、`stale`、`rejected`、`low_confidence` 的优先级选取。原因依次列出 `cloud`、`image`、`imu` 的细因。

队列同时限制每路条数和全局留存计费之和。每个样本按 Arrow C++ 可见的根缓冲容量、元数据表示和 Header 副本估算。样本内部共享根缓冲只计一次，不同样本分别计费。SDK 的 IPC 可以把发送端的非零偏移切片紧缩成偏移 0。预算以导入后可见的容量为准，无法计量 SDK 隐藏的分配、进程 RSS、当前输入、待发送组和发送端临时内存。入队将超限时优先提前结算旧参考。合法且单帧未超预算的当前候选在入队前即可参与此次结算，唯一模式选中后可直接消费。若结算组未命中新候选，先前的拒绝原因仍可出现在组诊断中。单路条数仍超限时淘汰该路最早采集的辅助样本，全局字节仍不足时淘汰全部辅助路中最早采集的样本。超过总预算的辅助帧拒绝进入缓存，超过总预算的合规参考帧在较早参考结算后使用当前候选立即决定。

单输入关闭时继续处理其他流并保留可用缓存。Dora C++ SDK v1.2.0 的 `InputClosed` 事件只公开类型。SDK 同样把自然结束和手动停止映射为 `Stop`。节点在首次 `Stop` 后继续接收尾部事件，最多等待 250 ms。看到 `AllInputsClosed` 时正常排空。截止前仍未看到通道关闭则取消未决定组。SDK 只提供通道状态，无法确认最初的停止原因。250 ms 约束读取阶段，正在处理的事件与同步 SDK 发送调用耗时另计。退出时只尝试发布一次尾段诊断，发布失败会写入错误日志。每组多端口分别发送。发送失败时记录组号、成功端口和失败详情，退出码为非零，剩余组计为取消。

## 配置

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `REFERENCE` | `cloud` | 已接入的参考端口。 |
| `WINDOW_MS` | `20` | 单侧窗口，0 为采集时间完全相等。 |
| `MAX_AGE_MS` | `100` | 最大采集年龄，0 为采集时间与决定时间完全相等。 |
| `MAX_WAIT_MS` | `40` | 等待预算，0 为立即决定。 |
| `UNIQUE` | `true` | 辅助样本最多使用一次，可设为 `false`。 |
| `QUEUE` | `16` | 每路缓存条数，包含参考队列。 |
| `QUEUE_BYTES` | `67108864` | 全局缓存字节预算。 |
| `DIAG_EVERY_MS` | `1000` | 诊断周期。 |

时间和容量参数使用十进制整数。时间可为零，容量和诊断周期须为正。启动时检查接线、参数文本、毫秒转纳秒和等待及诊断截止时间。后两类错误分别指明 `MAX_WAIT_MS` 和 `DIAG_EVERY_MS`。

## 诊断输出

`diag` 是 UTF-8 JSON 的 Arrow UInt8 数组，带独立递增的 Header 序号。诊断 Header 的坐标系为 `none`，时间是输出时的 Unix 纳秒。

- `version=1`，`run_state` 为 `running`、`finished`、`stopped` 或 `error`。`interval_ns` 表示实际统计时长。`config` 以纳秒或字节记录生效值。
- `streams.<端口>` 记录周期内的 `received`、`rejected`、`bad_header`、`bad_payload`、`placeholder`、`future_stamp`、`over_budget`、`evicted` 及最近一次拒绝原因。`outside_session` 计数隔离期间和早于会话边界的输入。`peak_retained_bytes` 记录本周期单个合法样本最高计费，涵盖超预算样本。`cached`、顶层 `pending` 和 `cached_bytes` 是发送诊断时的快照。
- `streams.<端口>.dt_ns` 统计所有已决定的实有成员，字段为 `count`、`min`、`max` 和 `bins`。五个区间依次为小于 −1 ms、[−1 ms, 0)、等于 0、(0, 1 ms]、大于 1 ms。无样本时计数和各桶为 0，最小值和最大值为 `null`。
- `groups_by_state` 按每组的主状态计数，其中 `paired` 等价于 `ok`。`valid_references`、`bad_references`、`decided`、`pressure_decisions` 是本周期计数。另有上游失败、输入关闭和会话重启统计。
- `delivery` 记录周期内的 `complete`、`partial_failure`、`total_failure` 和 `cancelled`。取消包含未到决定阶段的待决参考，以及决定后因发送中止而未尝试的组。`totals` 累计合规参考、已决定组和发送结果。无发送错误的正常排空中，累计合规参考数、已决定组数和完整发送数相等。

## 构建与使用

此节点的清单和 CMake 固定使用 Dora CLI 与官方 C++ SDK v1.2.0。令 `DORA_CPP_ROOT` 指向直接含 `include/`、`src/`、`lib/` 的解压根目录。还需要 CMake、支持 C++17 的编译器、可由 CMake 定位的 Arrow C++（已验证 18.0.0，最高 22.x）及 nlohmann_json ≥ 3.9。若依赖来自自选前缀，可通过 `CMAKE_PREFIX_PATH` 或 `Arrow_DIR` 指定。项目各目标与已验证的 SDK 桥接源码均使用 C++17。 [官方 SDK](https://github.com/dora-rs/dora/releases/tag/v1.2.0)

从 `dora-hub` 根目录构建并运行 CTest 和数据流示例。

```bash
export DORA_CPP_ROOT=/path/to/dora-cpp
node=node-hub/dora-time-align
cmake -S "$node" -B "$node/build" -DCMAKE_BUILD_TYPE=Release -DTIME_ALIGN_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
cmake --build "$node/build" --parallel 2
ctest --test-dir "$node/build" --output-on-failure
dora validate --node-manifest "$node/dora-node.yml"
(
  cd examples/dora-time-align
  dora validate --offline --strict-types dataflow.yml
  dora validate --offline --strict-types dataflow_three.yml
  dora run --stop-after 5s dataflow.yml
  dora run --stop-after 5s dataflow_three.yml
)
```

示例端点源码位于 `tests/support/endpoints.cpp`，两份数据流 YAML 位于 `examples/dora-time-align/`。两个示例由合成源、对齐节点和校验端组成，分别接入双路和三路，成功后自动退出。示例统一将 `MAX_AGE_MS` 调至 1000，容纳进程调度抖动。三路使用 `image` 作参考。示例和清单接线均使用 `queue_policy: backpressure`，让 Dora v1.2.0 通过守护进程按序递送数据与关闭通知。三路示例首组点云缺席，随后验证换序点云和占位具有相同 Schema。校验端还从真实 SDK 接收原图切片并核对节点的留存计费。接入实际数据流时，按 dataflow 文件的位置设置已编译节点的 `path`。

```yaml
- id: align
  path: ../../node-hub/dora-time-align/build/dora-time-align
  inputs:
    cloud:
      source: lidar/cloud
      queue_policy: backpressure
    image:
      source: camera/image
      queue_policy: backpressure
  outputs: [cloud, image, diag]
```

## 开发短检查

`tests/test_aligner.cpp` 用注入时钟和模拟发送器检查配对边界、乱序、上游恢复、容量压力、尾输入从 Stop 读到通道关闭及发送失败。`tests/test_transport.cpp` 使用 Arrow 和 SDK 检查 IMU 长度、图像切片及点云结构。启用 `BUILD_TESTING` 后，CTest 总会注册核心短检查，在完整构建中还注册传输和周期诊断短检查。`tests/test_diagnostics.cpp` 以注入时钟验证按组计数、偏差桶的 ±1 ms 和零边界、区间清零及累计连续性。双路和三路示例对照实际 `diag` JSON 的配置、组状态计数和各端口偏差。

只需验证核心库时，从仓库根目录执行以下命令。

```bash
node=node-hub/dora-time-align
cmake -S "$node" -B "$node/build/core-only" -DCMAKE_BUILD_TYPE=Release \
  -DTIME_ALIGN_BUILD_NODE=OFF -DTIME_ALIGN_BUILD_EXAMPLES=OFF -DBUILD_TESTING=ON
cmake --build "$node/build/core-only" --parallel 2
ctest --test-dir "$node/build/core-only" --output-on-failure
```

独立嵌入时，通过 CMake 关闭 `TIME_ALIGN_BUILD_NODE` 和 `TIME_ALIGN_BUILD_EXAMPLES`，链接 `dora_time_align_core` 并包含 `dora_time_align/aligner.hpp`。该目标会向使用方传递 C++17 编译要求。调用 `Aligner::push`、`tick` 和 `finish`，传入采集 Header、不透明的共享载荷句柄、实际留存字节数和可注入的 Unix／单调纳秒时钟。调用方按组取出成员和派生 Header，并根据 `next_deadline` 驱动空闲时结算。
