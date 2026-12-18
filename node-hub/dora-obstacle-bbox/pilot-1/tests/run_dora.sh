#!/usr/bin/env bash
# O-10 障碍物包围盒：唯一验收路径 —— 在 dora 上跑 4 组离线点簇场景，
# 外加 1 个负向场景（期望值故意写错，sink 必须失败）。
#
# 依赖：
#   - dora CLI（dora-rs-cli，`dora --version` 可用）
#   - dora C node API（DORA_ROOT 下 include/node_api.h + lib/libdora_node_api_c.a）
#   - CMake >= 3.16、C++17 编译器、nlohmann_json
#
# 用法（在本节点目录下，即 node-hub/dora-obstacle-bbox）：
#   DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
#   BUILD_DIR=build-dora DORA_BIN=/path/to/dora ./pilot-1/tests/run_dora.sh
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

build_dir="${BUILD_DIR:-build}"
dora_root="${DORA_ROOT:-$repo_root/third_party/dora}"
dora_bin="${DORA_BIN:-dora}"
log_dir="pilot-1/tests/logs"
sink_root="dataflow/sink_output"

echo "==> 校验 manifest 与 dataflow"
"$dora_bin" validate --node-manifest dora-node.yml > /dev/null
for scenario in s1 s2 s3 s4; do
    "$dora_bin" validate "dataflow/obstacle_bbox_${scenario}.yml" > /dev/null
done
"$dora_bin" validate dataflow/obstacle_bbox.yml > /dev/null

echo "==> 构建 dora 节点（$repo_root，DORA_ROOT=$dora_root）"
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT="$dora_root" ${EXTRA_CMAKE_ARGS:-}
cmake --build "$build_dir" --parallel

rm -rf "$log_dir" "$sink_root"
mkdir -p "$log_dir"

failures=0
declare -a results

for scenario in s1 s2 s3 s4; do
    dataflow="dataflow/obstacle_bbox_${scenario}.yml"
    log="$log_dir/${scenario}.log"
    objects="$sink_root/${scenario}/obstacle_list.jsonl"
    echo "==> dora run $dataflow"
    if ! "$dora_bin" run "$dataflow" > "$log" 2>&1; then
        echo "FAIL ${scenario}: dora run 退出码非 0（$log）"
        failures=$((failures + 1))
        results+=("${scenario}: FAIL (dora run 非 0 退出)")
        continue
    fi
    if ! grep -q "RESULT: PASS" "$log"; then
        echo "FAIL ${scenario}: sink 未打印 RESULT: PASS（$log）"
        failures=$((failures + 1))
        results+=("${scenario}: FAIL (sink 校验未通过)")
        continue
    fi
    if [ ! -s "$objects" ]; then
        echo "FAIL ${scenario}: 缺少 $objects"
        failures=$((failures + 1))
        results+=("${scenario}: FAIL (无输出文件)")
        continue
    fi
    frames="$(wc -l < "$objects" | tr -d ' ')"
    latency="$(grep -o "obb_ms avg=[0-9.]* max=[0-9.]*" "$log" | tail -n 1 || true)"
    echo "PASS ${scenario}: ${frames} 帧，${latency} → $objects"
    results+=("${scenario}: PASS (${frames} 帧, ${latency})")
done

# 负向场景：期望值故意写错，sink 必须失败。
negative_dataflow="dataflow/obstacle_bbox_negative.yml"
negative_log="$log_dir/negative.log"
echo "==> dora run $negative_dataflow（负向：期望 sink 失败）"
if "$dora_bin" run "$negative_dataflow" > "$negative_log" 2>&1; then
    echo "FAIL negative: dora run 竟然成功退出"
    failures=$((failures + 1))
    results+=("negative: FAIL (未按预期失败)")
elif ! grep -q "RESULT: FAIL" "$negative_log"; then
    echo "FAIL negative: sink 未打印 RESULT: FAIL"
    failures=$((failures + 1))
    results+=("negative: FAIL (sink 未报失败)")
else
    echo "PASS negative: sink 正确检出错误期望值"
    results+=("negative: PASS (sink 检出错误期望值)")
fi

echo
echo "==== 结果汇总 ===="
printf '%s\n' "${results[@]}"
echo "日志：$log_dir/"
echo "输出：$sink_root/<s1|s2|s3|s4>/obstacle_list.jsonl"

if [ "$failures" -ne 0 ]; then
    echo "FAILED: ${failures} 个场景未通过"
    exit 1
fi
echo "ALL SCENARIOS PASSED"
