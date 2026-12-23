[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Ready,
    [Parameter(Mandatory=$true)][string]$Meshopt,
    [string]$RunDir = 'runs\nsc17-kd-01',
    [switch]$Eager,
    [switch]$Background
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Python).Path
$dataRoot = (Resolve-Path -LiteralPath $Ready).Path
$nativeLib = (Resolve-Path -LiteralPath $Meshopt).Path
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
if (-not [IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $root $RunDir }
$RunDir = [IO.Path]::GetFullPath($RunDir)
$entry = Join-Path $PSScriptRoot 'run17.py'
if (-not (Test-Path -LiteralPath (Join-Path $dataRoot 'Whirlwind-4K.glb'))) {
    throw 'Ready must contain the checked Whirlwind-4K.glb'
}
if (-not ((Get-Command cl.exe -ErrorAction SilentlyContinue) -or (Get-Command g++.exe -ErrorAction SilentlyContinue))) {
    throw 'Initialize the VS 2022 x64 developer shell or use the previous x64 g++ toolchain.'
}
$arguments = @('-u', $entry, 'all', '--ready', $dataRoot, '--lib', $nativeLib, '--out', $RunDir, '--device', 'cuda')
if ($Eager) { $arguments += '--eager' }
$logRoot = Join-Path $root 'runs\nsc17-logs'
$null = New-Item -ItemType Directory -Force -Path $logRoot
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$log = Join-Path $logRoot ($stamp + '.log')
$errLog = Join-Path $logRoot ($stamp + '.err.log')
$quoted = foreach ($argValue in $arguments) {
    if ($argValue.Contains('"')) { throw 'Invalid path quote' }
    '"' + $argValue.TrimEnd('\') + '"'
}
$child = Start-Process -FilePath $exe -WorkingDirectory $root -ArgumentList ($quoted -join ' ') -PassThru -RedirectStandardOutput $log -RedirectStandardError $errLog
Write-Output "PID $($child.Id) | $RunDir"
Write-Output "Log $log"
Write-Output "Stderr $errLog"
if ($Background) { return }
$child.WaitForExit()
$child.Refresh()
if ($child.ExitCode -ne 0) {
    Get-Content -LiteralPath $errLog -Tail 30
    throw "NSC17 stopped with exit $($child.ExitCode)"
}
$progress = Get-Content -Raw -LiteralPath (Join-Path $RunDir 'progress.json') | ConvertFrom-Json
$gate = Get-Content -Raw -LiteralPath (Join-Path $RunDir 'gate.json') | ConvertFrom-Json
if ($progress.status -ne 'COMPLETED' -or $gate.status -ne 'GPU_PASS') { throw 'Incomplete CUDA run' }
Write-Output (Join-Path $RunDir 'report.md')
