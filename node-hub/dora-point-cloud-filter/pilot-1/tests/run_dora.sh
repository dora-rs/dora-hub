#!/usr/bin/env bash
# dora-point-cloud-filter：在 dora 上跑 4 组正向场景 + 1 组负向场景（Linux / macOS）。
# 与 run_dora.ps1 等价。
#
# 用法（在本节点根目录，即包含 CMakeLists.txt 的目录下）：
#   DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
#   SKIP_BUILD=1 DORA_BIN=dora ./pilot-1/tests/run_dora.sh   # 只跑场景，不重新构建
set -euo pipefail

NODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${NODE_ROOT}"

BUILD_DIR="${BUILD_DIR:-build}"
DORA_ROOT="${DORA_ROOT:-${NODE_ROOT}/third_party/dora}"
DORA_BIN="${DORA_BIN:-dora}"
LOG_DIR="pilot-1/tests/logs"
SINK_ROOT="dataflow/sink_output"

if [[ -z "${SKIP_BUILD:-}" ]]; then
    echo "==> 构建 dora 节点（${NODE_ROOT}，DORA_ROOT=${DORA_ROOT}）"
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT="${DORA_ROOT}"
    cmake --build "${BUILD_DIR}" --parallel
fi

rm -rf "${LOG_DIR}" "${SINK_ROOT}"
mkdir -p "${LOG_DIR}"

failures=0
declare -a results

run_scenario() {
    local id="$1"
    local dataflow="dataflow/point_cloud_filter_${id}.yml"
    local log="${LOG_DIR}/${id}.log"
    local summary="${SINK_ROOT}/${id}/summary.json"

    echo "==> dora run ${dataflow}"
    if ! "${DORA_BIN}" run "${dataflow}" >"${log}" 2>&1; then
        echo "FAIL ${id}: dora run 退出码非 0（${log}）"
        failures=$((failures + 1))
        results+=("${id}: FAIL (dora run 非 0 退出)")
        return
    fi
    if ! grep -q 'RESULT: PASS' "${log}"; then
        echo "FAIL ${id}: sink 未打印 RESULT: PASS（${log}）"
        failures=$((failures + 1))
        results+=("${id}: FAIL (sink 校验未通过)")
        return
    fi
    if [[ ! -f "${summary}" ]]; then
        echo "FAIL ${id}: 缺少 ${summary}"
        failures=$((failures + 1))
        results+=("${id}: FAIL (无 summary.json)")
        return
    fi

    local frames retention rate noise
    frames=$(wc -l <"${SINK_ROOT}/${id}/frames.jsonl" | tr -d ' ')
    retention=$(grep -o 'retention overall=[0-9.]*' "${log}" | tail -1 | cut -d= -f2)
    rate=$(grep -o 'output_rate_hz=[0-9.]*' "${log}" | tail -1 | cut -d= -f2)
    noise=$(grep -o 'noise_retention=[0-9.]*' "${log}" | tail -1 | cut -d= -f2)
    echo "PASS ${id}: ${frames} 帧，retention=${retention}，output_rate=${rate} Hz，noise_retention=${noise} -> ${summary}"
    results+=("${id}: PASS (${frames} 帧, retention=${retention}, rate=${rate} Hz)")
}

for id in s1 s2 s3 s4 s5; do
    run_scenario "${id}"
done

# 负向场景：回放少一帧点云，filter_sink 的帧数校验必须让数据流失败。
echo "==> dora run dataflow/point_cloud_filter_drop_cloud.yml（负向：期望 sink 失败）"
set +e
"${DORA_BIN}" run dataflow/point_cloud_filter_drop_cloud.yml >"${LOG_DIR}/drop_cloud.log" 2>&1
set -e
if grep -q 'RESULT: FAIL' "${LOG_DIR}/drop_cloud.log" &&
    grep -q 'FAIL stat frames == 3' "${LOG_DIR}/drop_cloud.log"; then
    echo 'PASS drop-cloud: sink 正确检出帧数不足'
    results+=('drop-cloud: PASS (sink 检出帧数不足)')
else
    echo "FAIL drop-cloud: sink 未按预期失败（${LOG_DIR}/drop_cloud.log）"
    failures=$((failures + 1))
    results+=('drop-cloud: FAIL (未检出帧数不足)')
fi

echo
echo '==== 结果汇总 ===='
for line in "${results[@]}"; do
    echo "${line}"
done
echo "日志：${LOG_DIR}"
echo "输出：${SINK_ROOT}/<s1|s2|s3|s4|s5>/{frames.jsonl,summary.json}"

if [[ "${failures}" -ne 0 ]]; then
    echo "FAILED: ${failures} 个场景未通过"
    exit 1
fi
echo 'ALL SCENARIOS PASSED'
