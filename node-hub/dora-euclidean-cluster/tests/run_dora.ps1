# dora-euclidean-cluster：在 dora 上跑 3 组离线雷达回放场景（Windows / PowerShell 版）。
# 另含 1 个负向场景：少回放一帧点云时 object_sink 必须失败。
#
# 与 run_dora.sh 等价，供 Windows 环境使用。
#
# 用法（在 node-hub/dora-euclidean-cluster 下）：
#   $env:DORA_ROOT = 'E:\path\to\dora-sdk'
#   .\tests\run_dora.ps1
param(
    [string]$BuildDir = 'build',
    [string]$DoraRoot = '',
    [string]$DoraBin = 'dora'
)

$ErrorActionPreference = 'Stop'
$nodeRoot = Split-Path -Parent $PSScriptRoot
Set-Location $nodeRoot

if (-not $DoraRoot) {
    $DoraRoot = if ($env:DORA_ROOT) { $env:DORA_ROOT } else { Join-Path $nodeRoot 'third_party\dora' }
}
$logDir = 'tests\logs'
$sinkRoot = 'dataflow\sink_output'

Write-Host "==> 构建 dora 节点（$nodeRoot，DORA_ROOT=$DoraRoot）"
& cmake -S . -B $BuildDir -DCMAKE_BUILD_TYPE=Release "-DDORA_ROOT=$DoraRoot"
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
& cmake --build $BuildDir --parallel
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

Remove-Item -Recurse -Force $logDir, $sinkRoot -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$results = @()
$failures = 0

foreach ($scenario in @('s1', 's2', 's3')) {
    $dataflow = "dataflow\euclidean_cluster_$scenario.yml"
    $log = Join-Path $logDir "$scenario.log"
    $objects = "$sinkRoot\$scenario\objects.jsonl"

    Write-Host "==> dora run $dataflow"
    & $DoraBin run $dataflow *> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL ${scenario}: dora run 退出码非 0（$log）"
        $failures++
        $results += "${scenario}: FAIL (dora run 非 0 退出)"
        continue
    }
    if (-not (Select-String -Path $log -Pattern 'RESULT: PASS' -Quiet)) {
        Write-Host "FAIL ${scenario}: sink 未打印 RESULT: PASS（$log）"
        $failures++
        $results += "${scenario}: FAIL (sink 校验未通过)"
        continue
    }
    if (-not (Test-Path $objects) -or (Get-Item $objects).Length -eq 0) {
        Write-Host "FAIL ${scenario}: 缺少输出 $objects"
        $failures++
        $results += "${scenario}: FAIL (无输出文件)"
        continue
    }
    $frames = @(Get-Content $objects).Count
    Write-Host "PASS ${scenario}: $frames 帧 LidarRawObject -> $objects"
    $results += "${scenario}: PASS ($frames 帧)"
}

# 负向场景：回放少一帧云，object_sink 的 cloud_frames 校验必须让数据流失败。
$dropDataflow = 'dataflow\euclidean_cluster_drop_cloud.yml'
$dropLog = Join-Path $logDir 'drop_cloud.log'
Write-Host "==> dora run $dropDataflow（负向：期望 sink 失败）"
# 该数据流按设计失败，dora run 可能返回非 0，这里只看 sink 的结论。
& $DoraBin run $dropDataflow *> $dropLog
$dropText = Get-Content $dropLog -Raw
if ($dropText -match 'RESULT: FAIL' -and $dropText -match 'FAIL cloud frames == 3') {
    Write-Host 'PASS drop-cloud: sink 正确检出丢帧'
    $results += 'drop-cloud: PASS (sink 检出丢帧)'
} else {
    Write-Host "FAIL drop-cloud: sink 未按预期失败（$dropLog）"
    $failures++
    $results += 'drop-cloud: FAIL (未检出丢帧)'
}

Write-Host ''
Write-Host '==== 结果汇总 ===='
$results | ForEach-Object { Write-Host $_ }
Write-Host "日志：$logDir"
Write-Host "输出：$sinkRoot\<s1|s2|s3|drop_cloud>\objects.jsonl"

if ($failures -ne 0) {
    Write-Host "FAILED: $failures 个场景未通过"
    exit 1
}
Write-Host 'ALL SCENARIOS PASSED'
