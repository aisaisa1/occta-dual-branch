# Dot-source from any location: . .\reproduction_setup\activate_doco.ps1
$env:MAMBA_ROOT_PREFIX = Join-Path $PSScriptRoot '.runtime\mamba'
$manager = Join-Path $PSScriptRoot '.runtime\micromamba.exe'
if (-not (Test-Path -LiteralPath $manager)) { throw 'Local Micromamba is missing.' }
(& $manager shell hook --shell powershell) | Out-String | Invoke-Expression
micromamba activate doco
if ($env:CONDA_PREFIX -ne (Join-Path $env:MAMBA_ROOT_PREFIX 'envs\doco')) {
    throw 'Unexpected environment prefix.'
}
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONUTF8 = '1'
