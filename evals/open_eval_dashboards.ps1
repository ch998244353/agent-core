<#
.SYNOPSIS
    一键启动 Inspect AI 可视化轨迹看板 (7575) + Promptfoo 测评看板 (15500) 并打开离线综合 HTML 战报。
#>
$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$LogsDir = Join-Path $Root "evals\logs_runner"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

$InspectExe = Join-Path $Root ".venv\Scripts\inspect.exe"
$InspectLogs = Join-Path $Root "evals\inspect_eval\logs"
$PfDir = Join-Path $Root "evals\promptfoo_app"
$PfConfigDir = Join-Path $PfDir ".promptfoo"
$HtmlReport = Join-Path $Root "evals\reports\eval_summary_report.html"

function Test-LocalPort([int]$Port) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $ar = $c.BeginConnect("127.0.0.1", $Port, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(300)
        if ($ok) { $c.EndConnect($ar) }
        $c.Close()
        return $ok
    } catch { return $false }
}

if (-not (Test-LocalPort 7575)) {
    Write-Host "[1/3] Starting Inspect AI View on http://127.0.0.1:7575 ..."
    Start-Process -FilePath $InspectExe `
        -ArgumentList @("view", "--log-dir", "`"$InspectLogs`"", "--host", "127.0.0.1", "--port", "7575") `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogsDir "inspect_view_out.log") `
        -RedirectStandardError (Join-Path $LogsDir "inspect_view_err.log")
} else {
    Write-Host "[1/3] Inspect AI View already running on http://127.0.0.1:7575"
}

if (-not (Test-LocalPort 15500)) {
    Write-Host "[2/3] Starting Promptfoo View on http://127.0.0.1:15500 ..."
    $pfCmd = "set PROMPTFOO_CONFIG_DIR=$PfConfigDir&& set PROMPTFOO_DISABLE_TELEMETRY=1&& .\node_modules\.bin\promptfoo.cmd view -n -p 15500"
    Start-Process -FilePath "cmd.exe" `
        -ArgumentList @("/c", $pfCmd) `
        -WorkingDirectory $PfDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogsDir "promptfoo_view_out.log") `
        -RedirectStandardError (Join-Path $LogsDir "promptfoo_view_err.log")
} else {
    Write-Host "[2/3] Promptfoo View already running on http://127.0.0.1:15500"
}

Start-Sleep -Seconds 3
Write-Host "[3/3] Opening dashboards in browser..."
Start-Process "http://127.0.0.1:7575"
Start-Process "http://127.0.0.1:15500"
if (Test-Path $HtmlReport) {
    Start-Process $HtmlReport
}
Write-Host "Done! Inspect AI: http://127.0.0.1:7575 | Promptfoo: http://127.0.0.1:15500 | HTML: $HtmlReport"
