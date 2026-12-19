# dora-lidar-distortion 示例

三条有限数据流均为 C++ 合成源 → 独立节点 → C++ 校验器。使用真实 Dora 传输，无需硬件、录包、ROS 或显示器。
按[节点说明](../../node-hub/dora-lidar-distortion/README.md)设置 SDK 和依赖，在仓库根执行。
推荐 CMake 3.22 以上，绘图用 Python 3 标准库。

```bash
set -euo pipefail
NODE=node-hub/dora-lidar-distortion
EX=examples/dora-lidar-distortion
cmake -S "$NODE" -B "$NODE/build" -DCMAKE_BUILD_TYPE=Release \
  -DDORA_CPP_ROOT="$DORA_CPP_ROOT" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DDISTORTION_BUILD_NODE=ON -DDISTORTION_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
cmake --build "$NODE/build" --parallel 2
ctest --test-dir "$NODE/build" --output-on-failure --no-tests=error
dora validate --node-manifest "$NODE/dora-node.yml"
export DISTORTION_EVIDENCE_DIR
DISTORTION_EVIDENCE_DIR=$(mktemp -d)
echo "$DISTORTION_EVIDENCE_DIR"
for flow in dataflow.yml missing-time.yml benchmark.yml; do
  dora validate --offline --strict-types "$EX/$flow"
  timeout -k 5s 60s dora run "$EX/$flow" 2>&1 | tee "$DISTORTION_EVIDENCE_DIR/$flow.log"
  test -s "$DISTORTION_EVIDENCE_DIR/$flow.ok"
done
python3 "$EX/plot.py" "$DISTORTION_EVIDENCE_DIR"
cat "$DISTORTION_EVIDENCE_DIR/latency.json"
```

`DISTORTION_EVIDENCE_DIR` 仅供示例校验器使用。指定已存在的空目录以隔离旧标记，不设时只在控制台校验。
正例和漏发时间示例的源在末帧发送后立即退出。Stop 可能早于末帧或汇总。
校验器与节点共用事件读取逻辑，自首次 Stop 起在 250 ms 预算内继续接收，等待 AllInputsClosed。
即使已收到汇总，仍检查随后到达的 cloud。只有流关闭且汇总、帧键集合、数量、Header、尺寸、
顺序、强度及误差全部符合预期才写 `.yml.ok`。排空超时、缺失、重复和异常退出均失败。
Dora CLI 自身的会话日志位于示例的 out 目录。

完整 CTest 中的 `drain` 和 `checker` 用可控时钟和事件序列复现 Stop 提前到达与不关闭的情况。
`duplicates`、`duplicate_transport` 核对同键同端口的畸形重发不会取消已接收的有效分量。
`rolling`、`diagnostics` 单独检查样本容量和 5000 条 IMU 输入。
正常滚动仅在诊断中累计 `counts.imu_evicted`，周期和最终汇总不重复计数。
性能流的 2310 条 IMU 样本未达到默认容量。

- `dataflow.yml` 依次发送 +90、−90、0 °/s 三帧，每帧 4000 点，100 ms，200 Hz IMU。
  解析墙角真值按 Z 轴负转角合成原始观测。校验器从节点实际输出取 XYZ，
  由解析式重算输入，比较同索引点与真值的三维欧氏距离，记录均方根和最大值。
  全部点须有限，RMSE ≤ 1e-4 m 且最大误差 < 1e-4 m，动态帧还要求原始 RMSE > 0.1 m、
  补偿后 ≤ 原始值的 1%。这些仅是无噪声夹具阈值。首帧的 rotation.csv 各列为真值、
  原始、补偿后的三对 XY，绘图脚本生成等比例 rotation.svg。
- `missing-time.yml` 保留全部接线，漏发序号 0 的时间向量，等待 600 ms 后发送完整的序号 1。
  期望 200 ms 到期后出现一次 `missing_point_time`，只收到序号 1 对应的成功输出。
  对照 stderr 与 missing-time.jsonl 的原始键和 timeout。若直接删去节点的 point_time 输入接线，
  应在启动时看到 `missing required input point_time` 并非零退出。
- `benchmark.yml` 每帧 100000 点，+90°/s，200 Hz，单线程事件循环。先发前 20 个 IMU 样本、
  点云和时间，延迟约 10 ms 后再发第 21 个 IMU 样本。预热 10 帧，接着按原始序号统计 100 帧。
  benchmark.jsonl 保存逐帧原始诊断，latency.json 以纳秒给出排序后的第 50、95、100 项。
  `core_ns` 计入校验、前缀旋转、逐点查找和写回。`processing_ns` 从最后所需事件接收返回到
  cloud 发送返回，包含最后事件的 Arrow 导入解码、调度、核心、输出编码与发送阻塞，排除先前已解码的输入和后续诊断。
  `wait_ns` 从首个帧分量到输入齐备，`imu_wait_ns` 从两个帧分量均到达到 IMU 补齐，
  因此后者包含在前者中。等待值包含期间的解码与调度。使用单调时钟，造数、检查和绘图在节点外完成。
  比较结果时同时记录 CPU、系统、编译器、构建模式及负载。
