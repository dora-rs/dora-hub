# dora-intent-recognition

基于人体姿态关键点的人机协作意图识别节点（对应 SOW 算子 **O-38：人类动作意图识别**）。

## 功能说明

`dora-intent-recognition` 在 `keypoints` 端口接收 COCO-17 人体关键点（既支持来自 `dora-yolo26-pose` 的 `camera_color_optical_frame` 图像坐标，也支持来自本体动捕系统的 `mocap_world` 物理坐标），在独立后台工作线程（`IntentWorkerThread`）中执行意图识别以避免阻塞 Dora 主事件循环，并在 `intent` 端口输出协作意图、规划动作提示（`continue`、`cooperate`、`yield`、`pause`、`hold`）及 SOW 4.2 七字段统一消息头。

- **可插拔模型注册表（`IntentModelRegistry`）**：内置几何与时序参考模型（`rule_based`）和占位模型（`placeholder`，默认恒输出 `intent_class="unknown"`、`confidence=0.0`、零分数向量与保守动作 `pause`；有人员关键点的正常输入经推理后标为 `validity="low_confidence"`，上游已为 `missing / stale / unpaired / rejected` 或人员列表为空时保留对应降级状态，所有输出均为非 `ok` 降级标记）。可通过 `O38_MODEL_NAME`、`config.yaml` 或可选的运行时 `model_switch` 端口完成原子化模型热切换，上下游零代码改动；若切换参数传入与处理器不一致的 `classes` 集合或顺序，会直接拒绝并保持当前模型与时间窗口不受影响。
- **配置驱动类别与共享区参数**：支持通过 `config.yaml` 或环境变量自定义意图类别集合 `classes`（非代码写死）、滑动窗口 `window_s`、置信度阈值 `confidence_threshold`、工作空间共享区包围盒 `workspace` 及 `keypoint_frame`。`rule_based` 按安全优先级 `stop > approach > reach > withdraw > idle` 仲裁（后退/尺度缩小绝不覆盖更高优先级的停止或靠近意图）；若命中的意图角色在当前 `classes` / `class_roles` 中未配置映射，则安全降级为 `unknown`（`validity="low_confidence"`、全零 `scores`、保守动作 `low_conf_action`），不会回落到无关类别。
- **安全优先降级与时间戳保护**：上游 `low_confidence`、意图置信度低于阈值、时间戳过期（`O38_MAX_AGE_MS > 0` → `validity="stale"`）、非法负载或自定义模型输出越界/`NaN` 时，均通过 `validity` 与 `reason` 显式上报并默认切入保守安全动作（`pause` / `hold`）；单帧发布异常会在工作线程内隔离记录而不中断后续帧。
- **补填时间标记透传**：完整保留上游（如 O-39）补填时间戳携带的 `stamp_missing=True` 标记并向下游输出，同时免于 `O38_MAX_AGE_MS` 误判过期，便于规划端区分传感器原始采集时间与节点补填时间。

## 输入端口

- `keypoints`（必填）：由 `dora_intent_recognition.contract` 定义的 COCO-17 Arrow `StructArray`（线格式与 `dora-sow-common` / `dora-yolo26-pose` 及本体动捕发布节点完全兼容，且本节点本身零外部私包依赖）。
- `model_switch`（可选）：运行时模型热切控制输入，支持模型名字符串、UTF-8 字节、JSON 对象（如 `{"model_name": "placeholder"}`）或单元素 Arrow 数组。

## 输出端口

- `intent`：单行带类型的 `cognition/v1/Intent` Arrow `StructArray`，核心字段为 `intent_class`、`confidence`、`scores: List<Float32>`（与配置 `classes` 顺序一一对应）、`window_start_ns: Int64`，并附带 `planner_action`、`model_name`、`model_version`、`primary_person_index`、`evidence` 及 SOW 4.2 七字段统一消息头与 `stamp_missing` 等扩展字段。

## 环境变量

| 变量名 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `O38_CONFIG` | string | `""` | 可选的外部 YAML 配置文件路径，用于覆盖包内默认 `config.yaml`。 |
| `O38_MODEL_NAME` | string | `rule_based` | 已注册的意图模型名称（`rule_based` 或 `placeholder`）。 |
| `O38_KEYPOINT_FRAME` | string | `camera_color_optical_frame` | 上游缺失坐标系时的默认坐标系（兼容旧别名 `O38_FRAME_ID`）。 |
| `O38_CLASSES` | string | `""` | 可选自定义意图类别列表（JSON 数组或逗号分隔，留空则沿用 `config.yaml` 中的 `classes`）。 |
| `O38_WINDOW_S` | float | `1.0` | 滑动时间窗口长度（秒），用于维护 `window_start_ns`。 |
| `O38_CONFIDENCE_THRESHOLD` | float | `0.55` | 判定 `validity="ok"` 的最低意图置信度阈值；低于该值标为 `low_confidence`（兼容旧别名 `O38_LOW_CONF_THRESHOLD`）。 |
| `O38_MAX_AGE_MS` | float | `0.0` | 允许的关键点最大时间延迟（毫秒）；`0.0` 关闭检查（适合离线回放），`> 0` 超时触发 `validity="stale"` 与保守 `pause`。 |
| `O38_QUEUE_SIZE` | int | `64` | 后台工作线程有界队列长度。 |

## 使用示例

```yaml
nodes:
  - id: intent
    hub: dora-rs/dora-intent-recognition@^0.1
    env:
      O38_MODEL_NAME: rule_based
    inputs:
      keypoints: mocap/keypoints
    outputs:
      - intent
```

完整可独立运行的 3 节点编排示例见 [`examples/intent-recognition/`](../../examples/intent-recognition/)。

## 本地安装、校验与独立 CI 预演

本节点已实现 **100% 自包含**（仅依赖公开 PyPI 包 `dora-rs`、`numpy`、`pyarrow`、`pyyaml`，无需提前安装 `dora-sow-common`、OpenCV 或 ONNX）：

```bash
# 方式 1：在当前环境本地可编辑安装
pip install --no-build-isolation --no-deps -e .

# 方式 2：按 dora-rs/dora-hub CI 同款隔离流程验证（uv + 固定 ruff==0.15.22 + pytest）
uv venv --seed -p 3.11
uv pip install .
uv run --with 'ruff==0.15.22' ruff check .
uv run --with 'ruff==0.15.22' ruff format --check .
uv run pytest -v

# 校验 Dora Hub 节点契约
dora validate --node-manifest dora-node.yml

# 运行标注 HRI 合成样本准确率与时延评测（含停止手势、安全降级与热切换联动）
python scripts/evaluate_hri.py --output-json hri_eval.json --output-log hri_eval.log
```
