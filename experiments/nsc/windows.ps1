[CmdletBinding()]
param(
    [ValidateSet('native','smoke','review','full','gpu','all')]
    [string]$Mode = 'native',
    [string]$GpuInputs,
    [string]$Distro,
    [switch]$Offline,
    [switch]$SkipSetup,
    [switch]$SkipGpu
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Venv = Join-Path $PSScriptRoot '.venv'
$Python = Join-Path $Venv 'Scripts\python.exe'
$env:PYTHONUTF8 = '1'

function Invoke-NscProgram {
    param([string]$Program, [string[]]$ArgList)
    & $Program @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE ($Program)."
    }
}

function Initialize-NscPython {
    param([bool]$WithCuda)
    if (-not $SkipSetup) {
        $Uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
        if (-not (Test-Path $Python)) {
            if ($Uv) { Invoke-NscProgram $Uv.Source @('venv','--python','3.12',$Venv) }
            else { Invoke-NscProgram 'py' @('-3.12','-m','venv',$Venv) }
        }
        $Req = Join-Path $PSScriptRoot 'requirements-windows.txt'
        if ($Uv) {
            Invoke-NscProgram $Uv.Source @('pip','install','--python',$Python,'-r',$Req)
            if ($WithCuda) {
                Invoke-NscProgram $Uv.Source @('pip','install','--python',$Python,'--index','https://download.pytorch.org/whl/cu128','torch==2.9.1+cu128')
            }
        } else {
            Invoke-NscProgram $Python @('-m','pip','install','-r',$Req)
            if ($WithCuda) {
                Invoke-NscProgram $Python @('-m','pip','install','torch==2.9.1+cu128','--extra-index-url','https://download.pytorch.org/whl/cu128')
            }
        }
    }
    if (-not (Test-Path $Python)) { throw "Missing NSC Python at $Python" }
    Invoke-NscProgram $Python @('-c','import sys; assert sys.version_info[:2]==(3,12); print(sys.executable)')
}

function Invoke-NscGpu {
    param([string]$InputsPath)
    if (-not $InputsPath -or -not (Test-Path (Join-Path $InputsPath 'manifest.json'))) {
        throw 'Use -GpuInputs with the gpu-inputs directory from a completed run.'
    }
    Invoke-NscProgram $Python @((Join-Path $PSScriptRoot 'gpu_bench.py'),$InputsPath)
}

function Invoke-NscLinux {
    param([string]$Profile)
    $RunId = 'runs/nsc-' + $Profile + '-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffffffZ')
    $WslArgs = @()
    if ($Distro) { $WslArgs += @('--distribution',$Distro) }
    $WslArgs += @('--cd',$Root,'--exec','bash','experiments/nsc/linux.sh',$Profile,'--out',$RunId)
    if ($Offline) { $WslArgs += '--offline' }
    if ($SkipSetup) { $WslArgs += '--skip-setup' }
    Invoke-NscProgram 'wsl.exe' $WslArgs
    $RunRoot = Join-Path $Root $RunId
    if (-not $SkipGpu) { Invoke-NscGpu (Join-Path $RunRoot 'gpu-inputs') }
}

if ($Mode -eq 'gpu' -and $SkipGpu) { throw 'Remove -SkipGpu for -Mode gpu.' }
$Train = $Mode -in @('native','all')
if ($Train -or -not $SkipGpu) { Initialize-NscPython $Train }
if ($Train) {
    $TrainArgs = @((Join-Path $PSScriptRoot 'selector.py'),'--device','cuda')
    if ($Offline) { $TrainArgs += '--offline' }
    Invoke-NscProgram $Python $TrainArgs
}
if ($Mode -eq 'gpu') { Invoke-NscGpu $GpuInputs }
if ($Mode -eq 'all') {
    Invoke-NscLinux 'smoke'
    Invoke-NscLinux 'review'
}
if ($Mode -in @('smoke','review','full')) { Invoke-NscLinux $Mode }
