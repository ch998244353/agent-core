# Launch Agent Web Workbench on an exclusive OS-assigned free port and open the browser.
$ErrorActionPreference = "Stop"

[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvFile = Join-Path $Root ".env"

if (Test-Path $EnvFile) {
    Get-Content $EnvFile -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -gt 0) {
            $key = $line.Substring(0, $idx).Trim()
            $val = $line.Substring($idx + 1).Trim().Trim("'`"")
            [Environment]::SetEnvironmentVariable($key, $val, "Process")
        }
    }
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$LaunchArgs = @("-m", "agent_web", "--workspace", $Root, "--port", "0", "--open", "--reuse-running") + $args

Push-Location $Root
try {
    if (Test-Path $VenvPython) {
        & $VenvPython @LaunchArgs
    } else {
        uv run python @LaunchArgs
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
