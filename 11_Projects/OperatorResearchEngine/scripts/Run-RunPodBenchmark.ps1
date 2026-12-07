[CmdletBinding()]
param(
    [string]$Model = 'qwen3-32b-awq',
    [int]$Iterations = 1,
    [double]$TimeoutSeconds = 300,
    # Empty: <runtime root>\benchmark-results\runpod-live-reliability-v1.
    [string]$OutputRoot = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ([string]::IsNullOrWhiteSpace($env:RUNPOD_API_KEY)) { throw 'Set RUNPOD_API_KEY in this PowerShell session.' }
if ([string]::IsNullOrWhiteSpace($env:RUNPOD_ENDPOINT_ID)) { throw 'Set RUNPOD_ENDPOINT_ID to the endpoint ID only.' }
$env:MODEL_PROVIDER = 'runpod'
$env:RUNPOD_MODEL = $Model

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Development environment is missing. Run Setup-Development.ps1 first.' }
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $WorkspaceRoot = (Resolve-Path (Join-Path $ProjectRoot '..\..')).Path
    $RuntimeRoot = if ($env:AGI_RUNTIME_ROOT) { $env:AGI_RUNTIME_ROOT } else {
        Join-Path (Split-Path $WorkspaceRoot -Parent) ((Split-Path $WorkspaceRoot -Leaf) + '_Runtime')
    }
    $OutputRoot = Join-Path $RuntimeRoot 'benchmark-results\runpod-live-reliability-v1'
}
& $Python -m operator_research_engine.live_benchmark --model $Model --iterations $Iterations --timeout-seconds $TimeoutSeconds --output-root $OutputRoot
exit $LASTEXITCODE
