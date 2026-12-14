# O-38 人机协作意图识别独立运行示例（`examples/intent-recognition`）

本目录提供 **`dora-intent-recognition`（O-38）的完全独立可运行编排示例**，不依赖 O-39（视觉关键点）也不依赖私有公共包，适合随 O-38 单独提交 PR（例如向 `dorarobotics-dev/dora-hub` 提交 `task/O-38-*` 分支）时作为可运行编排示例附带。

## 数据流结构

```text
mocap_source (8 帧动捕关键点) ──▶ dora-intent-recognition (O-38) ──▶ planner_sink (校验与安全动作映射)
```

- `dataflow.yml`：3 节点 Dora 1.1.0 编排文件，通过已安装的 `dora-intent-recognition` 命令启动 O-38。
- `mocap_source_node.py`：发布 8 帧标准 `mocap_world`（米，y 轴向上）COCO-17 动捕关键点，覆盖站立观望（`idle`）、靠近工作区（`approaching_workspace`）、伸手交接（`handover_reach`）、举手暂停（`stop_signal`）、遮挡低置信度（`low_confidence`）和人员离开（`missing`）。
- `planner_sink_node.py`：校验每条输出的 SOW 4.2 七字段消息头，将降级状态统一映射为保守 `pause`，在终端打印逐帧结果与最终统计，并支持通过 `O38_EXAMPLE_RECORD` 保存 JSON 运行记录。

## 运行方式

```bash
# 1. 安装独立节点（纯公开 PyPI 依赖）
pip install -e ../../node-hub/dora-intent-recognition

# 2. 校验数据流
dora validate dataflow.yml

# 3. 运行参考规则模型（rule_based）
O38_MODEL_NAME=rule_based dora run dataflow.yml

# 4. 切换占位模型（placeholder），验证模型零代码改动可替换
O38_MODEL_NAME=placeholder dora run dataflow.yml

# 5. 如需将运行记录落盘为 JSON（例如归档到 pilot-1/tests/）
O38_MODEL_NAME=rule_based O38_EXAMPLE_RECORD=o38_run_record.json dora run dataflow.yml
```
