#!/usr/bin/env bash
# dora-euclidean-cluster：唯一验收路径 —— 在 dora 上跑 3 组离线雷达回放场景。
#
# 依赖：
#   - dora CLI（dora-rs-cli，`dora --version` 可用）
#   - dora C node API（DORA_ROOT 下 include/node_api.h + lib/libdora_node_api_c.a）
#   - CMake >= 3.16、C++17 编译器、nlohmann_json
#
# 用法（在 node-hub/dora-euclidean-cluster 下）：
#   DORA_ROOT=/path/to/dora-sdk ./tests/run_dora.sh
#   BUILD_DIR=build-dora DORA_BIN=/path/to/dora ./tests/run_dora.sh
set -euo pipefail

node_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$node_root"

build_dir="${BUILD_DIR:-build}"
dora_root="${DORA_ROOT:-$node_root/third_party/dora}"
dora_bin="${DORA_BIN:-dora}"
log_dir="tests/logs"
sink_root="dataflow/sink_output"

echo "==> 构建 dora 节点（$node_root，DORA_ROOT=$dora_root）"
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT="$dora_root"
cmake --build "$build_dir" --parallel

rm -rf "$log_dir" "$sink_root"
mkdir -p "$log_dir"

failures=0
declare -a results

for scenario in s1 s2 s3; do
    dataflow="dataflow/euclidean_cluster_${scenario}.yml"
    log="$log_dir/${scenario}.log"
    objects="$sink_root/${scenario}/objects.jsonl"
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
    if [ "$frames" -lt 1 ]; then
        echo "FAIL ${scenario}: $objects 为空"
        failures=$((failures + 1))
        results+=("${scenario}: FAIL (0 帧)")
        continue
    fi
    echo "PASS ${scenario}: ${frames} 帧 LidarRawObject → $objects"
    results+=("${scenario}: PASS (${frames} 帧)")
done

echo
echo "==== 结果汇总 ===="
printf '%s\n' "${results[@]}"
echo "日志：$log_dir/"
echo "输出：$sink_root/<s1|s2|s3>/objects.jsonl"

if [ "$failures" -ne 0 ]; then
    echo "FAILED: ${failures} 个场景未通过"
    exit 1
fi
echo "ALL SCENARIOS PASSED"
