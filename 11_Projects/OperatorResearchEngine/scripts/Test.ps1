[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$WorkspaceRoot = (Resolve-Path (Join-Path $ProjectRoot '..\..')).Path
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Development environment is missing. Run Setup-Development.ps1 first.'
}

$TestRoots = @(
    (Join-Path $WorkspaceRoot '01_Core\Contracts\tests'),
    (Join-Path $WorkspaceRoot '01_Core\Evaluation\tests'),
    (Join-Path $WorkspaceRoot '06_Tools\tests'),
    (Join-Path $WorkspaceRoot '07_Models\Adapters\Ollama\tests'),
    (Join-Path $WorkspaceRoot '07_Models\Adapters\RunPod\tests'),
    (Join-Path $WorkspaceRoot '02_Agents\Runtime\tests'),
    (Join-Path $WorkspaceRoot '03_Cognition\tests'),
    (Join-Path $WorkspaceRoot '04_Memory\tests'),
    (Join-Path $WorkspaceRoot '05_Knowledge\tests'),
    (Join-Path $WorkspaceRoot '15_Monitoring\tests'),
    (Join-Path $WorkspaceRoot '10_Benchmarks\Runners\QwenBaseline\tests'),
    (Join-Path $ProjectRoot 'tests')
)

foreach ($TestRoot in $TestRoots) {
    # A moved or renamed folder must fail the gate, not quietly drop its tests.
    if (-not (Test-Path -LiteralPath $TestRoot -PathType Container)) {
        throw "Test folder is missing: $TestRoot"
    }
    & $Python -m unittest discover -v -s $TestRoot -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
