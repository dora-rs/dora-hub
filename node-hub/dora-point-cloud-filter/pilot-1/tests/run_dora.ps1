# dora-point-cloud-filter：在 dora 上跑 4 组正向场景（Windows / PowerShell 版）。
# 另含 1 个负向场景：回放少一帧点云时 filter_sink 必须失败。
#
# 与 run_dora.sh 等价，供 Windows 环境使用。
#
# 用法（在本节点根目录，即包含 CMakeLists.txt 的目录下）：
#   $env:DORA_ROOT = 'E:\path\to\dora-sdk'
#   .\pilot-1\tests\run_dora.ps1
#
# 只跑场景、不重新构建：
#   .\pilot-1\tests\run_dora.ps1 -SkipBuild -DoraBin E:\path\to\dora.exe
param(
    [string]$BuildDir = 'build',
    [string]$DoraRoot = '',
    [string]$DoraBin = 'dora',
    [string[]]$ExtraCMakeArgs = @(),
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$nodeRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $nodeRoot

if (-not $DoraRoot) {
    $DoraRoot = if ($env:DORA_ROOT) { $env:DORA_ROOT } else { Join-Path $nodeRoot 'third_party\dora' }
}
$logDir = 'pilot-1\tests\logs'
$sinkRoot = 'dataflow\sink_output'

if (-not $SkipBuild) {
    Write-Host "==> 构建 dora 节点（$nodeRoot，DORA_ROOT=$DoraRoot）"
    & cmake -S . -B $BuildDir -DCMAKE_BUILD_TYPE=Release "-DDORA_ROOT=$DoraRoot" @ExtraCMakeArgs
    if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
    & cmake --build $BuildDir --parallel
    if ($LASTEXITCODE -ne 0) { throw 'build failed' }
}

Remove-Item -Recurse -Force $logDir, $sinkRoot -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$scenarios = @(
    @{ Id = 's1'; Name = '近距城区：默认链（裁剪+去离群+降采样+点数上限）' },
    @{ Id = 's2'; Name = '盒外结构：crop_box 必须丢弃 40 m 之外的高层' },
    @{ Id = 's3'; Name = '时域门控：40 Hz 输入按 30 Hz 放行' },
    @{ Id = 's4'; Name = '满帧吞吐：40 Hz 输入，输出 >= 30 Hz' },
    @{ Id = 's5'; Name = '高噪点密度：去离群点能力' }
)

$results = @()
$failures = 0

foreach ($scenario in $scenarios) {
    $dataflow = "dataflow\point_cloud_filter_$($scenario.Id).yml"
    $log = Join-Path $logDir "$($scenario.Id).log"
    $summary = "$sinkRoot\$($scenario.Id)\summary.json"

    Write-Host "==> dora run $dataflow（$($scenario.Name)）"
    & $DoraBin run $dataflow *> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL $($scenario.Id): dora run 退出码非 0（$log）"
        $failures++
        $results += "$($scenario.Id): FAIL (dora run 非 0 退出)"
        continue
    }
    $text = Get-Content $log -Raw
    if ($text -notmatch 'RESULT: PASS') {
        Write-Host "FAIL $($scenario.Id): sink 未打印 RESULT: PASS（$log）"
        $failures++
        $results += "$($scenario.Id): FAIL (sink 校验未通过)"
        continue
    }
    if (-not (Test-Path $summary)) {
        Write-Host "FAIL $($scenario.Id): 缺少 $summary"
        $failures++
        $results += "$($scenario.Id): FAIL (无 summary.json)"
        continue
    }

    $frames = @(Get-Content "$sinkRoot\$($scenario.Id)\frames.jsonl").Count
    $retention = ($text | Select-String -Pattern 'retention overall=([\d.]+)' -AllMatches).Matches |
        ForEach-Object { $_.Groups[1].Value } | Select-Object -Last 1
    $rate = ($text | Select-String -Pattern 'output_rate_hz=([\d.]+)' -AllMatches).Matches |
        ForEach-Object { $_.Groups[1].Value } | Select-Object -Last 1
    $noise = ($text | Select-String -Pattern 'noise_retention=([\d.]+)' -AllMatches).Matches |
        ForEach-Object { $_.Groups[1].Value } | Select-Object -Last 1

    Write-Host ("PASS {0}: {1} 帧，retention={2}，output_rate={3} Hz，noise_retention={4} -> {5}" -f `
            $scenario.Id, $frames, $retention, $rate, $noise, $summary)
    $results += ("{0}: PASS ({1} 帧, retention={2}, rate={3} Hz)" -f $scenario.Id, $frames, $retention, $rate)
}

# 负向场景：回放少一帧点云，filter_sink 的帧数校验必须让数据流失败。
$dropDataflow = 'dataflow\point_cloud_filter_drop_cloud.yml'
$dropLog = Join-Path $logDir 'drop_cloud.log'
Write-Host "==> dora run $dropDataflow（负向：期望 sink 失败）"
# 该数据流按设计失败，dora run 会返回非 0，这里只看 sink 的结论。
& $DoraBin run $dropDataflow *> $dropLog
$dropText = Get-Content $dropLog -Raw
if ($dropText -match 'RESULT: FAIL' -and $dropText -match 'FAIL stat frames == 3') {
    Write-Host 'PASS drop-cloud: sink 正确检出帧数不足'
    $results += 'drop-cloud: PASS (sink 检出帧数不足)'
} else {
    Write-Host "FAIL drop-cloud: sink 未按预期失败（$dropLog）"
    $failures++
    $results += 'drop-cloud: FAIL (未检出帧数不足)'
}

Write-Host ''
Write-Host '==== 结果汇总 ===='
$results | ForEach-Object { Write-Host $_ }
Write-Host "日志：$logDir"
Write-Host "输出：$sinkRoot\<s1|s2|s3|s4|s5>\{frames.jsonl,summary.json}"

if ($failures -ne 0) {
    Write-Host "FAILED: $failures 个场景未通过"
    exit 1
}
Write-Host 'ALL SCENARIOS PASSED'
# 负向场景的 dora run 按设计返回非 0，这里显式归零，避免把 $LASTEXITCODE 带出去。
exit 0
