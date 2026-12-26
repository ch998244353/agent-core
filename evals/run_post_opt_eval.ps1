<#
.SYNOPSIS
    DeepSeek 账户充值后，一键运行优化后的 Inspect AI (48题 + 12x3稳定性) 与 Promptfoo 双版本同屏对比，并自动刷新战报。
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== [1/4] Inspect AI: Optimized 48-Task Full Benchmark ==="
uv run inspect eval evals/inspect_eval/agent_tasks.py@agent_benchmark_48 `
    --model mockllm/model -T profile=current --max-samples 4 `
    --tags optimized,full48 --log-dir evals/inspect_eval/logs --display plain

Write-Host "=== [2/4] Inspect AI: Optimized 12-Task x 3-Epoch Stability (pass@3 / pass^3) ==="
uv run inspect eval evals/inspect_eval/agent_tasks.py@agent_stability_12 `
    --model mockllm/model -T profile=current --epochs 3 --max-samples 4 `
    --tags optimized,stability3x --log-dir evals/inspect_eval/logs --display plain

Write-Host "=== [3/4] Promptfoo: Side-by-Side Baseline vs Optimized Matrix (24 Tasks) ==="
Set-Location (Join-Path $Root "evals\promptfoo_app")
$env:PROMPTFOO_CONFIG_DIR = Join-Path $Root "evals\promptfoo_app\.promptfoo"
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
& ".\node_modules\.bin\promptfoo.cmd" eval -c promptfooconfig_compare.yaml --no-cache -o results/promptfoo_compare_24.json

Write-Host "=== [4/4] Regenerate Interactive HTML & Markdown Comparison Reports ==="
Set-Location $Root
uv run python evals/scripts/generate_report.py
Write-Host "All post-optimization evaluations and reports updated! Run evals\open_eval_dashboards.ps1 to view."
