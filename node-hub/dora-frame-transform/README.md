# dora-frame-transform 点云坐标变换节点

将点云从传感器坐标系转换到指定的机器人坐标系或世界坐标系。节点启动时加载一次坐标系字典和静态外参，并在运行期间维护一棵位姿树（PoseTree）。同一帧点云的所有点共用一次变换结果。

| 使用场景 | 接入方式 | 示例 |
| --- | --- | --- |
| 将雷达点云转换到车体坐标系 | 只接入 `cloud`，使用静态外参 | [静态变换](../../examples/dora-frame-transform/dataflow.yml) |
| 使用最近收到的有效位姿转换到里程计坐标系 | 接入 `cloud` 和 `pose`，使用兼容模式 | [单动态边兼容模式](../../examples/dora-frame-transform/dataflow_dynamic.yml) |
| 按点云采集时间对齐位姿 | 接入 `cloud` 和 `pose`，设置 `TIME_MODE=aligned` | [单动态边插值](../../examples/dora-frame-transform/dataflow_aligned.yml) |
| 经两条动态边转换到地图坐标系 | 接入 `cloud` 和 `tf`，使用 DPT1 报文 | [多动态边插值](../../examples/dora-frame-transform/dataflow_wire.yml) |

## 输入与输出

| 端口 | 方向 | 数据约定 |
| --- | --- | --- |
| `cloud` | 必需输入 | `std/media/v1/PointCloud[fields=xyzi]`，消息头携带采集时间和源坐标系 `frame_id` |
| `pose` | 可选输入 | `std/math/v1/Pose`，`frame_id` 为父坐标系，元数据中的 `child_frame` 为子坐标系 |
| `tf` | 可选输入 | 每个 Arrow `UInt8` 数组承载一个 DPT1 v1 报文。该封装尚未声明标准 Dora 类型 |
| `cloud` | 输出 | 展平后的点云，`frame_id` 设为 `TARGET_FRAME`，保留输入的 `stamp_ns` 和 `source` |
| `diag` | 输出 | 诊断信息采用 JSON 格式，编码为 UTF-8 字节后通过 Arrow `UInt8` 数组发送 |

### 点云格式

每帧点云占一行 Arrow `Struct`，包含三个非空字段，分别为 `points: large_binary`、`width: uint32` 和 `height: uint32`。`points` 按顺序存放 `width × height` 个点。

- 默认每个点占 16 字节，依次存放四个小端序 `float32` 值。XYZ 的单位为米，第四个值是强度。节点保留点序和强度的原始四个字节，包括 NaN 的位模式和带符号的零。
- 仅传输 XYZ 时，每点占 12 字节。请设置 `POINT_FIELDS=xyz`，并同步修改发送端和接收端的点云类型声明。
- 输出的 `width` 等于点数，`height=1`。允许空点云。非有限坐标按 IEEE 浮点规则参与运算，可能影响其他坐标。
- 输出序号 `header_seq` 从 0 开始，仅在成功发布后递增。

## 坐标系与时间

示例使用 [1.1.0 版坐标系字典](tests/fixtures/frames.yml) 和 [1.0.0 版静态外参](tests/fixtures/extrinsics.yml)。`transforms` 下的安装关系用 `translation_m` 和 `rotation_xyzw` 表示子坐标系在父坐标系中的位姿。动态位姿沿用这一方向。

`pose` 的单行结构体包含以米为单位的 `position.{x,y,z}` 和单位四元数 `orientation.{x,y,z,w}`。各字段必须为有限浮点数，四元数模长的允许误差为 `1e-6`。变换方向为 `p_target = T_target_from_source × p_source`。字典拒绝的别名及表示无空间含义的 `none` 均不能作为变换端点。

### 位姿选择

纯静态路径无需位姿。路径包含动态边时，按以下规则选择样本。

- **兼容模式 `compat`** 仅使用当前动态边上最后成功接收的位姿，即使该位姿的采集时间更早。切换动态边后，旧边立即失效。解析失败时保留上一次有效位姿，缺少有效位姿时丢弃当前点云。点云和位姿均有效时，采集时间差的绝对值恰好为 100 ms 仍有效。超过该边界 1 ns 时仍发布点云，并标记 `validity=stale`、`reason=stale_pose`。
- **时间对齐模式 `aligned`** 要求所有输入使用同一时钟域，时间戳为正整数纳秒。每条动态边都必须精确命中点云采集时刻，或提供间隔不超过 `MAX_GAP_MS` 的前后两个样本。PoseTree 对平移做线性插值，对旋转做最短弧球面线性插值（SLERP），不做外推。同一时间戳以后一次成功写入为准。历史缓冲区满后，拒绝比当前最早样本更早的写入。

点云已降级时保留其状态和原因。否则，从源坐标系向目标坐标系依次检查各边，先检查前一个样本，再检查后一个样本。传播首个降级位姿的状态，并给原因加上 `pose_` 前缀。精确命中时只检查命中的样本。DPT1 报文不携带质量字段。

### 等待与丢弃

时间对齐模式下，尚无样本或缺少后一个样本时，点云可以入队等待。采集时刻早于已有历史、插值间隔过大或缺少必要静态外参时，节点丢弃当前点云。队列达到容量上限时，拒绝新到的点云。

每次成功更新后，节点按到达顺序重试等待中的点云。已满足条件的点云可以先于仍在等待的点云发布。节点使用单调时钟判断超时，即使没有新输入也会处理过期项。单个端口关闭后，其他端口仍可工作。节点停止或输入流结束时，剩余等待项计入丢弃统计。

## 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TARGET_FRAME` | 必填 | 输出点云的目标坐标系 |
| `DORA_FRAMES`、`DORA_EXTRINSICS` | 必填 | 分别指向 `frames.dictionary` 和 `frames.extrinsics` 使用的文件。这两个保留变量须在数据流中设置 |
| `POINT_FIELDS` | `xyzi` | 点记录格式，支持 `xyzi` 和 `xyz` |
| `DIAG_EVERY` | `10` | 每处理多少帧点云发送一次诊断，须为正整数 |
| `NODE_ID` | Dora 节点标识 | 覆盖诊断消息中的来源 |
| `TIME_MODE` | 接入 `tf` 时为 `aligned`，其余为 `compat` | 只接入 `pose` 时可选 `aligned`。接入 `tf` 时不能使用 `compat` |
| `POSE_CHILDREN` | 未设置 | 同时接入两个位姿端口时必填。用英文逗号分隔由 `pose` 更新的动态子坐标系名称，其余动态边由 `tf` 更新 |
| `HISTORY` | `64` | 每条动态边保留 1 至 1024 个样本。插值至少需要 2 个样本 |
| `MAX_GAP_MS` | `200` | 插值前后两个样本的最大间隔，范围为 1 至 60000 毫秒 |
| `WAIT_MS` | `50` | 最长等待时间，范围为 1 至 60000 毫秒 |
| `QUEUE_FRAMES` | `4` | 最多等待 1 至 128 帧点云 |
| `QUEUE_BYTES` | `8388608` | 等待队列中点数据与消息头字符串的总字节数上限，范围为 1 至 268435456 |

### DPT1 报文与更新权限

先发送 `FrameManifest`。节点根据字典核对规范的 UTF-8 帧名及其 FNV-1a 键。帧名可以按任意顺序发送，后续清单可扩展已有映射。每个报文包含 1 至 256 条记录，含 16 字节报文头在内最多为 20496 字节。当前协议库要求主机使用小端序。

| 报文 | 允许的操作 |
| --- | --- |
| `DynamicBatch` | 写入带采集时间戳的动态位姿 |
| `StaticBatch` | 为字典已声明但尚未标定的安装关系补写一次静态外参，时间戳必须为 0 |
| `RemoveEdgeBatch` | 删除当前由 `tf` 维护且处于活动状态的动态边 |

报文不能覆盖本地标定、改变父子关系或变换方向，也不能越权更新其他端口维护的边。任一记录不合法时拒绝整批报文。位姿树内部一致性检查失败时，进程终止。

## 诊断

诊断消息使用坐标系 `none`、节点标识、独立序号和纳秒级系统时间。每帧点云到达时只计一次。节点在完成指定数量的发布或丢弃决定后发送诊断，因此排队等待可能推迟报告。

| 字段 | 含义 |
| --- | --- |
| `in`、`out`、`drops` | 累计输入、发布及分类丢弃次数。错误位姿和被拒绝的报文不增加点云输入计数 |
| `items`、`bytes` | 本周期解码的点数及点云逻辑字节数。有效行按点数据长度加 16 字节计算，解码失败时按 Arrow 缓冲区大小计算 |
| `loop_ns` | 点变换循环耗时，含输出载荷分配 |
| `node_ns` | 从接收输入到发送完成或丢弃的耗时 |
| `wait_ns`、`proc_ns` | 前者为排队等待时间，不含重试计算。后者为扣除等待时间后的处理耗时 |
| `pending`、`peak_frames`、`peak_bytes` | 当前排队帧数，以及进程启动以来的队列帧数峰值和字节数峰值 |
| `pid` | 节点进程标识，供外部采样使用 |

点云错误包括 `bad_frame`、`bad_header`、`malformed`、`no_pose`、`history`、`gap`、`disconnected`、`overflow`、`timeout` 和 `closed`。位姿解码错误记为 `bad_pose`。报文错误包括 `bad_wire`、`bad_manifest`、`wire_limit`、`unknown_key`、`old_sample` 和 `conflict`。

## 构建与运行

准备 Git、rustup 和 Rust 1.95 或更高版本。节点通过仓库源码分发，Cargo 使用 `Cargo.lock` 中锁定的 Dora 1.1.0、Arrow 59 和 PoseTree 0.1.0。Dora 的变换库、PoseTree 和 DPT1 协议库仍通过固定 Git 修订获取。待 crates.io 提供兼容的发行依赖，并验证 Cargo 打包和发布演练后，可恢复 crate 发布。

### 使用官方 Dora CLI

安装 [官方 Dora CLI 1.1.0](https://github.com/dora-rs/dora/releases/tag/v1.1.0) 或 [1.2.0](https://github.com/dora-rs/dora/releases/tag/v1.2.0)，让 `dora` 指向所选版本。从 `dora-hub` 仓库根目录构建节点、示例生成器和校验器，然后运行[静态兼容示例](../../examples/dora-frame-transform/dataflow_portable.yml)。

```bash
cargo build --locked --release -p dora-frame-transform
cargo build --locked --release -p dora-frame-transform --examples
(
  cd examples/dora-frame-transform || exit 1
  dora validate dataflow_portable.yml
  dora run dataflow_portable.yml
)
```

运行其余三个模式时，在示例目录用 Python 3 和 PyYAML（实测 6.0.3）生成同目录的兼容数据流。生成文件保留 `DORA_FRAMES`、`DORA_EXTRINSICS` 和 `TARGET_FRAME`，节点仍按这些变量在运行时加载坐标系字典和外参。官方 CLI 的预检使用通用数据流规则，坐标系声明的预检需使用下面的固定分支。

```bash
(
  cd examples/dora-frame-transform || exit 1
  python3 - <<'PY' || exit 1
from pathlib import Path
import yaml

for mode in ("dynamic", "aligned", "wire"):
    source = Path(f"dataflow_{mode}.yml")
    flow = yaml.safe_load(source.read_text(encoding="utf-8"))
    flow.pop("frames", None)
    for node in flow["nodes"]:
        node.pop("input_frames", None)
        node.pop("output_frames", None)
    output = source.with_stem(f"{source.stem}_portable")
    output.write_text(yaml.safe_dump(flow, sort_keys=False), encoding="utf-8")
PY
  for f in dataflow_{dynamic,aligned,wire}_portable.yml; do
    dora validate "$f" || exit 1
    dora run "$f" || exit 1
  done
)
```

### 使用固定分支执行坐标系预检

如需预检坐标系声明，可从仓库根目录在独立路径构建固定修订的 CLI。先完成上节的两条 `cargo build`。

```bash
CLI_ROOT="$(mktemp -d)"
DORA_SRC="$CLI_ROOT/dora"
git clone --filter=blob:none --no-checkout https://github.com/dorarobotics-dev/dora.git "$DORA_SRC"
git -C "$DORA_SRC" checkout --detach 89d8f7a98ae2d712756ae2f460b901a3b38ecca2
cargo install --locked --path "$DORA_SRC/binaries/cli" --root "$CLI_ROOT"
"$CLI_ROOT/bin/dora" validate --node-manifest node-hub/dora-frame-transform/dora-node.yml
(
  cd examples/dora-frame-transform || exit 1
  for f in dataflow.yml dataflow_dynamic.yml dataflow_aligned.yml; do
    "$CLI_ROOT/bin/dora" validate "$f" || exit 1
    "$CLI_ROOT/bin/dora" run "$f" || exit 1
  done
)
```

固定分支的预检会拒绝包含两条动态边的路径。`dataflow_wire.yml` 可以直接运行。

```bash
(
  cd examples/dora-frame-transform || exit 1
  "$CLI_ROOT/bin/dora" run dataflow_wire.yml
)
```

### 静态数据流接线示例

以下是完整的[静态兼容数据流](../../examples/dora-frame-transform/dataflow_portable.yml)。相对路径以 `examples/dora-frame-transform/` 为起点，示例使用仓库根目录下的 `target/`。

```yaml
nodes:
  - id: sample
    path: ../../target/release/examples/ft-sample
    build: cargo build --locked --release -p dora-frame-transform --example ft-sample
    outputs: [cloud]
    output_types:
      cloud: "std/media/v1/PointCloud[fields=xyzi]"

  - id: ft
    path: ../../target/release/dora-frame-transform
    build: cargo build --release -p dora-frame-transform
    inputs: {cloud: sample/cloud}
    outputs: [cloud, diag]
    input_types:
      cloud: "std/media/v1/PointCloud[fields=xyzi]"
    output_types:
      cloud: "std/media/v1/PointCloud[fields=xyzi]"
    env:
      TARGET_FRAME: base_link
      DORA_FRAMES: ../../node-hub/dora-frame-transform/tests/fixtures/frames.yml
      DORA_EXTRINSICS: ../../node-hub/dora-frame-transform/tests/fixtures/extrinsics.yml
      DIAG_EVERY: "2"

  - id: check
    path: ../../target/release/examples/ft-check
    build: cargo build --locked --release -p dora-frame-transform --example ft-check
    inputs: {cloud: ft/cloud, diag: ft/diag}
    env: {MODE: static}
```

`sample` 发送两帧雷达点云，`ft` 将点云从 `rslidar` 转换到 `base_link`，每处理两帧发送一次诊断。`check` 接收 `ft/cloud` 和 `ft/diag`，核对坐标、强度、采集时间、来源和诊断。

接入实际传感器时，用传感器节点替换 `sample`，将 `ft` 的 `cloud` 输入接到实际点云输出。确保传感器声明的坐标系与点云头中的 `frame_id` 一致，并使用设备对应的坐标系字典和外参。示例中的 `check` 只校验预设数据，实际应用中应替换为下游节点。

### 按节点清单单独构建

如果通过[节点清单](dora-node.yml)使用该节点，从仓库根目录执行以下命令。命令在节点目录内构建，生成的 `node-hub/dora-frame-transform/target/release/dora-frame-transform` 与清单的 `entrypoint` 对应。

```bash
(
  cd node-hub/dora-frame-transform || exit 1
  cargo build --release --target-dir target
)
```

运行完整数据流还需要示例生成器和校验器，请使用“使用官方 Dora CLI”中的构建命令。

### 示例预期结果

| 数据流 | 目标坐标系 | 预期输出（XYZI） |
| --- | --- | --- |
| `dataflow.yml` | `base_link` | `[0.25,0,0.25,7]` 和 `[1.25,-2,0.75,42]` |
| `dataflow_dynamic.yml` | `odom` | 兼容模式下复用一条位姿，得到 `[1,2.25,0.85,7]` 和 `[3,3.25,1.35,42]` |
| `dataflow_aligned.yml` | `odom` | 在 1000 和 1100 毫秒的位姿之间按 1050 毫秒插值，得到 `[1.9961947,0.0871557,0,7]` |
| `dataflow_wire.yml` | `map` | 两条动态边的插值权重分别为 1/4 和 1/2，得到 `[0.9128443,1.9961947,0,7]` |

前两个示例分别在 `1000000000` 和 `1040000000` 纳秒发送相同的两个点 `[0,0,0,7]` 和 `[1,-2,0.5,42]`。校验器检查采集头、强度位模式、诊断以及 XYZ 坐标，坐标绝对误差不得超过 `1e-6` 米。两个时间对齐示例将最长等待时间设为 500 毫秒，以容纳启动时各输入的到达时间差。

## 使用限制

节点直接读取无需等待的输入，并一次性分配变换后的点数据。点云入队时需要额外复制一次，Dora 在进程间传输时也可能复制数据。变换循环耗时不包含传输时间。

字典最多容纳 256 个坐标系，每条路径最多 64 跳。位姿降级原因按 UTF-8 编码后最多 256 字节。各数据源需自行同步时钟。节点按整帧变换，不执行逐点运动补偿。真实传感器接线与板端性能需另行验证。
