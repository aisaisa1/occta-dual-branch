# D1 pilot supervisor: 6 arms x 2 streams, sequential on one GPU.
# V-* arms run in the baseline doco env; D-* arms run in AnaNC (plan: two-interpreter).
# Resume-safe: d1_runner skips (arm, stream) jobs that already have stream_complete.json.
$ErrorActionPreference = "Continue"

$repo    = "C:\Users\s2\cl try\DOCO"
$ananc   = "C:\Users\s2\cl try\ANANC\AnaNC\scripts\python.exe"
$doco    = "C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe"
$runRoot = "D:\DOCO_D1_PILOT"
$logRoot = Join-Path $runRoot "_logs"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

$env:CUDA_VISIBLE_DEVICES     = "0"
$env:PYTHONDONTWRITEBYTECODE  = "1"
$env:CUBLAS_WORKSPACE_CONFIG  = ":4096:8"
$env:HF_HUB_OFFLINE           = "1"
$env:TRANSFORMERS_OFFLINE     = "1"
$env:PYTHONIOENCODING         = "utf-8"
$env:OMP_NUM_THREADS          = "1"
$env:MKL_NUM_THREADS          = "1"

$streams = @("imagenet_c_places365", "laion_c_places365")
$arms = @(
    @{ name = "D-NRM"; py = $ananc; label = "ananc" },
    @{ name = "D-NAT"; py = $ananc; label = "ananc" },
    @{ name = "D-FRZ"; py = $ananc; label = "ananc" },
    @{ name = "V-NAT"; py = $doco;  label = "doco"  },
    @{ name = "V-NRM"; py = $doco;  label = "doco"  },
    @{ name = "V-FRZ"; py = $doco;  label = "doco"  }
)

$results = @()
$supervisorT0 = Get-Date
foreach ($arm in $arms) {
    foreach ($stream in $streams) {
        $tag    = "$($arm.name)__${stream}"
        $log    = Join-Path $logRoot "$tag.log"
        $done   = Join-Path $runRoot "$($arm.name)\$stream\stream_complete.json"
        if (Test-Path $done) {
            Write-Host "=== SKIP $tag (already complete) ==="
            $results += [pscustomobject]@{ arm = $arm.name; stream = $stream; exit = 0; minutes = 0; status = "skipped_complete" }
            continue
        }
        $t0 = Get-Date
        Write-Host "=== START $tag $(Get-Date -Format o) ==="
        Push-Location $repo
        try {
            & $arm.py -B -X utf8 -m research_integration.dino_pr.d1_runner `
                --arm $arm.name --stream-id $stream --env-label $arm.label `
                --run-root $runRoot *>&1 | Tee-Object -FilePath $log
            $code = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        $minutes = [int]((Get-Date) - $t0).TotalMinutes
        Write-Host "=== END $tag exit=$code elapsed=${minutes}min ==="
        $results += [pscustomobject]@{ arm = $arm.name; stream = $stream; exit = $code; minutes = $minutes; status = "ran" }
    }
}

$elapsedTotal = [int]((Get-Date) - $supervisorT0).TotalMinutes
$results | Format-Table -AutoSize
$results | Export-Csv -Path (Join-Path $logRoot "supervisor_summary.csv") -NoTypeInformation
Write-Host "SUPERVISOR_DONE total_elapsed_min=$elapsedTotal failures=$(($results | Where-Object { $_.exit -ne 0 }).Count)"
if ($results | Where-Object { $_.exit -ne 0 }) { exit 1 } else { exit 0 }
