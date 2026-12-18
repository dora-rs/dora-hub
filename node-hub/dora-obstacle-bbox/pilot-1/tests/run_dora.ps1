# O-10 障碍物包围盒：在 dora 上跑 4 组离线点簇场景 + 1 个负向场景（Windows / PowerShell 版）。
#
# 与 run_dora.sh 等价。用法：
#   .\pilot-1\tests\run_dora.ps1
#   .\pilot-1\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk -DoraBin E:\path\to\dora.exe
#
# 本机（无 MSVC，用 MSYS2 g++ 链接官方 MSVC 版 dora C 库）需要额外链接参数，见
# pilot-1/tests/run-log.md 的“Windows / MinGW 上的链接差异”，通过 -ExtraCMakeArgs 传入；
# Linux 上留空即可。
param(
    [string]$BuildDir = 'build',
    [string]$DoraRoot = '',
    [string]$DoraBin = 'dora',
    [string[]]$ExtraCMakeArgs = @()
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repoRoot

if (-not $DoraRoot) {
    $DoraRoot = if ($env:DORA_ROOT) { $env:DORA_ROOT } else { Join-Path $repoRoot 'third_party\dora' }
}
$logDir = 'pilot-1\tests\logs'
$sinkRoot = 'dataflow\sink_output'

Write-Host "==> 校验 manifest 与 dataflow"
& $DoraBin validate --node-manifest dora-node.yml | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'dora validate --node-manifest failed' }
$dataflows = @('s1', 's2', 's3', 's4') | ForEach-Object { "dataflow\obstacle_bbox_$_.yml" }
$dataflows += 'dataflow\obstacle_bbox.yml'
foreach ($dataflow in $dataflows) {
    & $DoraBin validate $dataflow | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "dora validate $dataflow failed" }
}

Write-Host "==> 构建 dora 节点（DORA_ROOT=$DoraRoot）"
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
    $dataflow = "dataflow\obstacle_bbox_$scenario.yml"
    $log = Join-Path $logDir "$scenario.log"
    $objects = "$sinkRoot\$scenario\obstacle_list.jsonl"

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
    $latency = (Select-String -Path $log -Pattern 'obb_ms avg=[0-9.]+ max=[0-9.]+' |
        Select-Object -Last 1).Matches.Value
    Write-Host "PASS ${scenario}: $frames 帧，$latency -> $objects"
    $results += "${scenario}: PASS ($frames 帧, $latency)"
}

# 负向场景：期望值故意写错，sink 必须失败。
$negativeDataflow = 'dataflow\obstacle_bbox_negative.yml'
$negativeLog = Join-Path $logDir 'negative.log'
Write-Host "==> dora run $negativeDataflow（负向：期望 sink 失败）"
& $DoraBin run $negativeDataflow *> $negativeLog
if ($LASTEXITCODE -eq 0) {
    Write-Host 'FAIL negative: dora run 竟然成功退出'
    $failures++
    $results += 'negative: FAIL (未按预期失败)'
} elseif (-not (Select-String -Path $negativeLog -Pattern 'RESULT: FAIL' -Quiet)) {
    Write-Host 'FAIL negative: sink 未打印 RESULT: FAIL'
    $failures++
    $results += 'negative: FAIL (sink 未报失败)'
} else {
    Write-Host 'PASS negative: sink 正确检出错误期望值'
    $results += 'negative: PASS (sink 检出错误期望值)'
}

Write-Host ''
Write-Host '==== 结果汇总 ===='
$results | ForEach-Object { Write-Host $_ }
Write-Host "日志：$logDir"
Write-Host "输出：$sinkRoot\<s1|s2|s3|s4>\obstacle_list.jsonl"

if ($failures -ne 0) {
    Write-Host "FAILED: $failures 个场景未通过"
    exit 1
}
Write-Host 'ALL SCENARIOS PASSED'
# 负向场景的 `dora run` 按设计返回 1，$LASTEXITCODE 会残留成 1；这里显式清零。
exit 0
