# DOCO benchmark suite runner for Windows PowerShell 5.1.
# Operates on an existing verified micromamba Python executable, without activation.
# IMPORTANT: exit-code success does not constitute metric or paper reproduction validation.
param(
    [ValidateSet('Table1','Table2','Closed','All')]
    [string]$Stage = 'Table1',
    [string[]]$Methods = @('doco'),
    [switch]$ExtraRatios,
    [switch]$ExtraSeverity1
)

$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\s2\cl try\DOCO'
$data = 'D:\datasets\DOCO'
$python = Join-Path $repo 'reproduction_setup\.runtime\mamba\envs\doco\python.exe'
$work = Join-Path $repo 'imagenet'
$out = Join-Path $repo 'reports\phase2_doco_reproduction'
$env:DATA_ROOT = $data
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

if (-not (Test-Path -LiteralPath $python)) { throw "Missing environment Python: $python" }
if (-not (Test-Path -LiteralPath $data)) { throw "Missing data root: $data" }
if (-not (Test-Path -LiteralPath (Join-Path $work 'octta_main.py'))) { throw 'Missing DOCO entrypoint' }
New-Item -ItemType Directory -Force -Path $out | Out-Null
# Do not re-source activate_doco.ps1: it renames Function:\prompt and fails
# when the user's PowerShell session already has the (doco) environment active.
# Launch from the existing activated (doco) PowerShell session.
Set-Location $work

$ood = @('places365','textures','inaturalist','sun','ssb-hard','ninco_ood_classes')
$closed = @('imagenet-c','laion-c','imagenet-a','imagenet-sketch','imagenet-r')
$laionOrder = @('mosaic','vertical_lines','glitched','luminance','geometric_shapes','sticker')

function Make-LaionConfig([string]$base, [string]$target, [string]$dataset, [int]$severity, [bool]$isClosed) {
    # PyYAML already exists in the validated doco environment.
    $pyCode = @'
import sys, yaml
src, dst, dataset, severity, mode = sys.argv[1:]
with open(src, encoding='utf-8') as stream:
    cfg = yaml.safe_load(stream)
cfg['CORRUPTION'] = {
  'ID_BENCHMARK': 'laion_c',
  'DATASET': 'laion-c' if mode == 'closed' else 'imagenet',
  'NUM_OOD_SAMPLES': 0 if mode == 'closed' else 5000,
  'NUM_EX': 5000,
  'SEVERITY': [int(severity)],
  'TYPE': ['mosaic', 'vertical_lines', 'glitched', 'luminance', 'geometric_shapes', 'sticker']
}
if mode != 'closed':
    cfg['CORRUPTION']['OOD_DATASET'] = dataset
with open(dst, 'w', encoding='utf-8') as stream:
    yaml.safe_dump(cfg, stream, sort_keys=False)
'@
    & $python -c $pyCode $base $target $dataset "$severity" $(if ($isClosed) {'closed'} else {'open'})
    if ($LASTEXITCODE -ne 0) { throw "Failed to write temporary LAION config: $target" }
}

function Run-One([string]$relativeName, [string]$entry, [string]$cfgPath, [string[]]$overrides) {
    $runDir = Join-Path $out $relativeName
    $marker = Join-Path $runDir 'process_exit_0.marker'
    if (Test-Path -LiteralPath $marker) {
        Write-Host "SKIP previous exit-0 run: $relativeName (still verify summary/coverage)" -ForegroundColor Yellow
        return
    }
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $saveDir = Join-Path $runDir 'official_output'
    New-Item -ItemType Directory -Force -Path $saveDir | Out-Null
    $stdout = Join-Path $runDir 'stdout.log'
    $stderr = Join-Path $runDir 'stderr.log'
    $metadata = Join-Path $runDir 'command.txt'
    $arguments = @('-B', $entry, '--cfg', $cfgPath, '--data_dir', $data, 'RNG_SEED', '1') + $overrides + @('TEST.BATCH_SIZE', '64', 'SAVE_DIR', $saveDir)
    (@("Timestamp: $(Get-Date -Format o)", "Repo commit: $(git -C $repo rev-parse HEAD)", "Working dir: $work", "Executable: $python", "Arguments:") + $arguments) | Set-Content -LiteralPath $metadata -Encoding UTF8
    Write-Host "RUN $relativeName" -ForegroundColor Cyan
    # Python subprocess writes both streams directly to files and propagates exit code.
    # This avoids Windows PowerShell 5.1 interpreting stderr log lines as terminating errors.
    $launcher = @'
import subprocess, sys
python, stdout_path, stderr_path, *arguments = sys.argv[1:]
with open(stdout_path, 'w', encoding='utf-8') as stdout, open(stderr_path, 'w', encoding='utf-8') as stderr:
    result = subprocess.run([python] + arguments, stdout=stdout, stderr=stderr, check=False)
sys.exit(result.returncode)
'@
    & $python -c $launcher $python $stdout $stderr @arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { throw "FAILED $relativeName (exit $exitCode); see $stderr and $stdout" }
    "Exit code 0 at $(Get-Date -Format o). NOT YET METRIC-VERIFIED." | Set-Content -LiteralPath $marker
    Write-Host "EXIT 0 $relativeName; inspect official logs and 15/6-domain coverage before declaring reproduced" -ForegroundColor Green
}

$stages = if ($Stage -eq 'All') { @('Table1','Table2','Closed') } else { @($Stage) }
foreach ($s in $stages) {
    foreach ($method in $Methods) {
        $baseCfg = Join-Path $work "cfgs\ood_$method.yaml"
        if (-not (Test-Path -LiteralPath $baseCfg)) { throw "Missing original method config: $baseCfg" }
        if ($s -eq 'Table1') {
            $ratios = if ($ExtraRatios) { @(50,10,20,30,40) } else { @(50) }
            foreach ($ratio in $ratios) {
                $nOOD = [int][math]::Round((5000.0 * $ratio) / (100.0 - $ratio), 0, [MidpointRounding]::ToEven)
                foreach ($dataset in $ood) {
                    Run-One "table1\ratio_$ratio\$method\$dataset" 'octta_main.py' $baseCfg @(
                        'CORRUPTION.ID_BENCHMARK','imagenet_c','CORRUPTION.OOD_DATASET',$dataset,
                        'CORRUPTION.NUM_OOD_SAMPLES',"$nOOD",'CORRUPTION.NUM_EX','5000',
                        'OPTIM.DOCO_BETA','0.5','OPTIM.DOCO_PROMPT_NUM','8'
                    )
                }
            }
        } elseif ($s -eq 'Table2') {
            $severities = if ($ExtraSeverity1) { @(3,1) } else { @(3) }
            foreach ($severity in $severities) {
                foreach ($dataset in $ood) {
                    $relative = "table2\sev$severity\$method\$dataset"
                    $runDir = Join-Path $out $relative
                    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
                    $tempCfg = Join-Path $runDir 'laion_effective_config.yaml'
                    Make-LaionConfig $baseCfg $tempCfg $dataset $severity $false
                    Run-One $relative 'octta_main.py' $tempCfg @(
                        'CORRUPTION.DATASET','imagenet','CORRUPTION.ID_BENCHMARK','laion_c',
                        'CORRUPTION.OOD_DATASET',$dataset,'CORRUPTION.NUM_OOD_SAMPLES','5000',
                        'CORRUPTION.NUM_EX','5000','OPTIM.DOCO_BETA','0.0','OPTIM.DOCO_PROMPT_NUM','9'
                    )
                }
            }
        } elseif ($s -eq 'Closed') {
            foreach ($dataset in $closed) {
                $relative = "closed\$dataset\$method"
                $config = $baseCfg
                $benchmark = 'imagenet_c'
                if ($dataset -eq 'laion-c') {
                    $runDir = Join-Path $out $relative
                    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
                    $config = Join-Path $runDir 'laion_closed_effective_config.yaml'
                    Make-LaionConfig $baseCfg $config $dataset 3 $true
                    $benchmark = 'laion_c'
                }
                Run-One $relative 'octta_closed_main.py' $config @(
                    'CORRUPTION.DATASET',$dataset,'CORRUPTION.ID_BENCHMARK',$benchmark,
                    'CORRUPTION.NUM_OOD_SAMPLES','0','CORRUPTION.NUM_EX','5000'
                )
            }
        }
    }
}
Write-Host 'Selected runs exited 0. Verify metric logs, output population and table mapping before calling this a reproduction.' -ForegroundColor Green
