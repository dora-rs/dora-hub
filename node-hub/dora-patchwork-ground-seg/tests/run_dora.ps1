# dora-patchwork-ground-seg（Patchwork++）：在 dora 上跑 4 组离线雷达回放场景（Windows / PowerShell 版）。
#
# 与 run_dora.sh 等价，供 Windows 环境使用。
#
# 用法（在 node-hub/dora-patchwork-ground-seg 下）：
#   $env:DORA_ROOT = 'E:\path\to\dora-sdk'
#   .\tests\run_dora.ps1
#
# 本机（无 MSVC，用 MSYS2 g++ 链接官方 MSVC 版 dora C 库）需要额外链接参数，
# 用法见 tests/run-log.md 的“Windows / MinGW 上的链接差异”，通过
# -ExtraCMakeArgs 传入；Linux 上留空即可。
param(
    [string]$BuildDir = 'build',
    [string]$DoraRoot = '',
    [string]$DoraBin = 'dora',
    [string[]]$ExtraCMakeArgs = @()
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
$cmakeArgs = @('-S', '.', '-B', $BuildDir, '-DCMAKE_BUILD_TYPE=Release', "-DDORA_ROOT=$DoraRoot") + $ExtraCMakeArgs
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
& cmake --build $BuildDir --parallel
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

Remove-Item -Recurse -Force $logDir, $sinkRoot -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$results = @()
$failures = 0

foreach ($scenario in @('s1', 's2', 's3', 's4')) {
    $dataflow = "dataflow\ground_segmentation_$scenario.yml"
    $log = Join-Path $logDir "$scenario.log"
    $frames = Join-Path $sinkRoot "$scenario\frames.jsonl"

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
    if (-not (Test-Path $frames) -or (Get-Item $frames).Length -eq 0) {
        Write-Host "FAIL ${scenario}: 缺少输出 $frames"
        $failures++
        $results += "${scenario}: FAIL (无输出文件)"
        continue
    }
    $frameCount = @(Get-Content $frames).Count
    $latency = (Select-String -Path $log -Pattern 'segment_ms avg=[0-9.]+ max=[0-9.]+' |
        Select-Object -Last 1).Matches.Value
    Write-Host "PASS ${scenario}: $frameCount 帧，$latency -> $frames"
    $results += "${scenario}: PASS ($frameCount 帧, $latency)"
}

Write-Host ''
Write-Host '==== 结果汇总 ===='
$results | ForEach-Object { Write-Host $_ }
Write-Host "日志：$logDir"
Write-Host '输出：dataflow\sink_output\<s1|s2|s3|s4>\frames.jsonl'

if ($failures -ne 0) {
    Write-Host "FAILED: $failures 个场景未通过"
    exit 1
}
Write-Host 'ALL SCENARIOS PASSED'
