#Requires -Version 5.1
<#
run_remaining.ps1 -- launcher MANUAL (start / resume / progress) untuk audit
native KMeans routing DOCO di research_integration/native_kmeans_failure_audit.

Sumber kebenaran yang dipakai (semuanya sudah ada; tidak ada nama file atau
flag CLI yang dikarang):
  * Manifest 126 kondisi : coverage_matrix.csv (kolom benchmark, corruption,
                           ood_dataset, severity, num_id, num_ood, combo_id),
                           dicek silang dengan audit_integrity.json
                           (total_target_conditions=126, 90/36, sev 5/3, 5000/5000).
  * Runner               : run_audit.py --resume --benchmark {imagenet_c|laion_c|all}
                           (satu-satunya CLI yang tersedia; hasil `run_audit.py --help`).
   * Batas stream         : <output-root>/runs/<combo_id>_state.json. run_audit.py
                            menulis state SETELAH cache+meta, jadi state.json valid =
                            stream selesai secara atomik; dipakai sebagai-satunya
                            tanda COMPLETE.
   * Integritas           : audit_integrity.json (sha256 cache/meta 12 stream pertama).

LOKASI (semua keluaran di drive D, kode + baseline di repo drive C):
   * Root keluaran        : $OutputRoot = D:\DOCO_ROUTING_AUDIT
                            (runs\, cache\, progress\, laporan hasil)
   * Repo (C)             : semua .py/.ps1 + coverage_matrix.csv,
                            audit_integrity.json, README.md (baseline read-only
                            bagi launcher; tidak pernah ditulis saat eksekusi)
   * Dataset              : D:\datasets\DOCO (hanya dibaca)
   * run_audit.py dipanggil dengan --output-dir dan --cache-dir eksplisit, jadi
     tidak ada penulisan ganda ke cache lama di repo.

MODEL EKSEKUSI (penting):
  * Satu continual stream = satu kombinasi (corruption x OOD) = satu iterasi
    loader yang utuh, dengan prompt state dan history pool KMeans yang harus
    berlanjut di sepanjang stream. Launcher TIDAK PERNAH memecah satu stream.
    Satu PASS = satu proses python yang menjalankan seluruh stream dalam satu
    benchmark secara berurutan seperti manifest (urutan get_all_combinations),
    sama seperti protocol native-nya.
  * Resume HANYA di batas stream yang artefaknya sudah lengkap. run_audit.py
    memang tidak punya checkpoint mid-stream, jadi stream yang terputus diulang
    dari awal -- itulah satu-satunya boundary yang aman.
  * Stream gagal dicatat FAILED dengan pesan error, TIDAK PERNAH ditandai
    COMPLETE. Stream yang artefaknya tidak konsisten dicatat INVALID.

YANG TIDAK DIUBAH:
  * File DOCO asli dan benchmark artifact tidak disentuh. Launcher ini hanya
    menulis di D:\DOCO_ROUTING_AUDIT\progress\.
  * run_audit.py sendiri yang menulis <root>\cache\ dan <root>\runs\ (artefak audit).
  * generate_outputs.py TIDAK dijalankan otomatis (dia menimpa
    coverage_matrix.csv / README / heatmap).
  * Data lama di repo (cache/runs/progress) TIDAK dihapus oleh skrip ini;
    penghapusan hanya lewat rencana cleanup yang disetujui manual.

MODE:
  -Mode Start      preflight + jalankan sisa stream (resume otomatis)
  -Mode Progress   progres + estimasi waktu + blocker dataset   (default)
  -Mode Failed     daftar stream gagal + pesan errornya
  -Mode Validate   bukti bahwa native routing / continual state tidak berubah

Contoh:
  powershell -ExecutionPolicy Bypass -File ".\run_remaining.ps1" -Mode Start
  powershell -ExecutionPolicy Bypass -File ".\run_remaining.ps1" -Mode Start -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet('Start', 'Progress', 'Failed', 'Validate')]
    [string]$Mode = 'Progress',

    [ValidateSet('imagenet_c', 'laion_c', 'all')]
    [string]$Benchmark = 'all',

    # Berapa kali satu PASS benchmark boleh diulang bila proses python crash.
    [int]$MaxPassRetries = 1,

    [int]$PollSeconds = 10,

    # Bunuh proses pass bila tidak ada progres dan tidak ada output selama N menit (0 = mati).
    [int]$IdleTimeoutMin = 60,

    # Satu PASS tambahan per benchmark untuk stream yang gagal setelah pass pertama.
    [switch]$RetryFailed,

    # Lewati verifikasi sha256 artefak lama saat preflight Start.
    [switch]$SkipHashCheck,

    # Validate: lewati hash dan pemeriksaan isi npz.
    [switch]$Quick,

    # Start: jalankan seluruh preflight/laporan tanpa menjalankan benchmark.
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Path -- diverifikasi terhadap isi repo, identik dengan audit_config.py dan
# run_doco_benchmarks.ps1 (DATA_DIR = D:\datasets\DOCO, python env doco).
# ---------------------------------------------------------------------------
$Repo          = 'C:\Users\s2\cl try\DOCO'
$AuditDir      = Join-Path $Repo 'research_integration\native_kmeans_failure_audit'
# Root KELUARAN audit (drive D). Semua artefak -- state, cache, meta, prompts,
# progress, log pass, ringkasan -- ditulis di sini. Repo di C hanya menampung
# KODE + berkas kontrol (coverage_matrix.csv, audit_integrity.json, README.md)
# yang dibaca sebagai baseline dan tidak pernah ditulis oleh launcher.
# Struktur di bawah root ini identik dengan layout lama di repo:
#   <root>\runs\     <combo_id>_state.json, audit_summary.json, log DOCO
#   <root>\cache\    <combo_id>_cache.npz, _meta.jsonl, _prompts.npy
#   <root>\progress\ progress.json, events.jsonl, logs\, summaries\
$OutputRoot    = 'D:\DOCO_ROUTING_AUDIT'
$RunsDir       = Join-Path $OutputRoot 'runs'
$CacheDir      = Join-Path $OutputRoot 'cache'
$RunAuditPy    = Join-Path $AuditDir 'run_audit.py'
$CoverageCsv   = Join-Path $AuditDir 'coverage_matrix.csv'
$IntegrityJson = Join-Path $AuditDir 'audit_integrity.json'
$Python        = Join-Path $Repo 'reproduction_setup\.runtime\mamba\envs\doco\python.exe'
$DataDir       = 'D:\datasets\DOCO'
$ProgressDir   = Join-Path $OutputRoot 'progress'
$ProgressFile  = Join-Path $ProgressDir 'progress.json'
$EventsFile    = Join-Path $ProgressDir 'events.jsonl'
$LogDir        = Join-Path $ProgressDir 'logs'
$SummaryDir    = Join-Path $ProgressDir 'summaries'

$script:Rows      = $null
$script:Integrity = $null
$script:Completed = @{}

# ---------------------------------------------------------------------------
# Util dasar
# ---------------------------------------------------------------------------
function ConvertTo-Hashtable {
    param($Value)
    if ($null -eq $Value) { return $null }
    if ($Value -is [System.Collections.IDictionary]) {
        $h = @{}
        foreach ($k in @($Value.Keys)) { $h[$k] = ConvertTo-Hashtable $Value[$k] }
        return $h
    }
    if ($Value -is [System.Management.Automation.PSCustomObject]) {
        $h = @{}
        foreach ($p in $Value.PSObject.Properties) { $h[$p.Name] = ConvertTo-Hashtable $p.Value }
        return $h
    }
    if ($Value -is [System.Collections.IEnumerable] -and $Value -isnot [string]) {
        $arr = @()
        foreach ($i in $Value) { $arr += , (ConvertTo-Hashtable $i) }
        return , $arr
    }
    return $Value
}

function Get-FileLen {
    param([string]$Path)
    try { if (Test-Path -LiteralPath $Path) { (Get-Item -LiteralPath $Path).Length } else { 0 } } catch { 0 }
}

function Get-Sha256 {
    param([string]$Path)
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLower()
}

function New-Dir {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { New-Item -ItemType Directory -Force -Path $Path | Out-Null }
}

function Write-Event {
    param([string]$Event, [hashtable]$Data)
    $rec = @{ ts = (Get-Date -Format o); event = $Event }
    if ($Data) { foreach ($k in $Data.Keys) { $rec[$k] = $Data[$k] } }
    Add-Content -LiteralPath $EventsFile -Value (($rec | ConvertTo-Json -Compress -Depth 5)) -Encoding UTF8
}

function Format-Duration {
    param([int64]$Seconds)
    if ($Seconds -le 0) { return '0m' }
    if ($Seconds -ge 3600) { return ('{0}h {1}m' -f [int][math]::Floor($Seconds / 3600), [int][math]::Floor(($Seconds % 3600) / 60)) }
    if ($Seconds -ge 60) { return ('{0}m {1}s' -f [int][math]::Floor($Seconds / 60), ($Seconds % 60)) }
    return ('{0}s' -f $Seconds)
}

# ---------------------------------------------------------------------------
# Progress store -- ditulis atomik setiap kali ada stream selesai / gagal
# ---------------------------------------------------------------------------
function Load-ProgressDoc {
    if (-not (Test-Path -LiteralPath $ProgressFile)) { return $null }
    try {
        $raw = Get-Content -LiteralPath $ProgressFile -Raw -ErrorAction Stop
        if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
        return ConvertTo-Hashtable ($raw | ConvertFrom-Json)
    } catch {
        Write-Host ("  [WARN] progress.json tidak terbaca ({0}); progres dihitung ulang dari artefak." -f $_.Exception.Message) -ForegroundColor Yellow
        return $null
    }
}

function Save-ProgressDoc {
    param([hashtable]$Doc)
    $Doc['updated'] = (Get-Date -Format o)
    $tmp = $ProgressFile + '.tmp'
    $Doc | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $ProgressFile -Force
}

function New-ProgressDoc {
    @{
        schema   = 'doco-native-kmeans-audit-progress/1'
        created  = (Get-Date -Format o)
        updated  = $null
        manifest = @{ source = 'coverage_matrix.csv'; total = 0; imagenet_c = 0; laion_c = 0 }
        baseline = $null
        streams  = @{}
        passes   = @()
    }
}

# ---------------------------------------------------------------------------
# Manifest: coverage_matrix.csv, dicek silang dengan audit_integrity.json
# ---------------------------------------------------------------------------
function Get-Manifest {
    if (-not (Test-Path -LiteralPath $CoverageCsv)) { throw "Manifest tidak ada: $CoverageCsv" }
    if (-not (Test-Path -LiteralPath $IntegrityJson)) { throw "Berkas integritas tidak ada: $IntegrityJson" }

    $rows     = @(Import-Csv -LiteralPath $CoverageCsv)
    $integrity = ConvertTo-Hashtable (Get-Content -LiteralPath $IntegrityJson -Raw | ConvertFrom-Json)

    $problems = @()
    if ($rows.Count -ne 126) { $problems += "coverage_matrix.csv berisi $($rows.Count) baris, diharapkan 126" }
    if ([int]$integrity.total_target_conditions -ne 126) { $problems += "audit_integrity.json total_target_conditions=$($integrity.total_target_conditions)" }

    foreach ($g in ($rows | Group-Object benchmark)) {
        $expected = 0
        if ($g.Name -eq 'imagenet_c') { $expected = [int]$integrity.imagenet_c_target }
        if ($g.Name -eq 'laion_c')   { $expected = [int]$integrity.laion_c_target }
        if ($g.Count -ne $expected)  { $problems += "$($g.Name): $($g.Count) baris, diharapkan $expected" }
    }

    $ids = @($rows | ForEach-Object { $_.combo_id })
    if (($ids | Select-Object -Unique).Count -ne $rows.Count) { $problems += 'combo_id duplikat di manifest' }

    foreach ($r in $rows) {
        $proto = $integrity.protocol.($r.benchmark)
        if (-not $proto) { $problems += "benchmark tidak dikenal: $($r.benchmark)"; continue }
        if ([int]$r.severity -ne [int]$proto.severity) { $problems += "$($r.combo_id): severity $($r.severity) != $($proto.severity)" }
        if ([int]$r.num_id -ne [int]$proto.num_id)     { $problems += "$($r.combo_id): num_id $($r.num_id) != $($proto.num_id)" }
        if ([int]$r.num_ood -ne [int]$proto.num_ood)   { $problems += "$($r.combo_id): num_ood $($r.num_ood) != $($proto.num_ood)" }
    }

    if ($problems.Count -gt 0) {
        throw ("Manifest tidak konsisten:`n  - " + ($problems -join "`n  - "))
    }

    $script:Integrity = $integrity
    return $rows
}

function Get-RowsForBench {
    param([string]$Bench)
    if ($Bench -eq 'all') { return $script:Rows }
    return @($script:Rows | Where-Object { $_.benchmark -eq $Bench })
}

# ---------------------------------------------------------------------------
# Status per stream -- artefak adalah kebenaran, bukan isi progress.json
# ---------------------------------------------------------------------------
function Test-StateProtocol {
    # Mengembalikan daftar masalah protokol; kosong = valid.
    param($Row, $State)

    $issues = @()
    if (-not $State) { return @('state.json tidak terbaca') }

    if ([string]$State.combo_id     -ne [string]$Row.combo_id)     { $issues += "combo_id $($State.combo_id) != $($Row.combo_id)" }
    if ([string]$State.benchmark    -ne [string]$Row.benchmark)    { $issues += "benchmark $($State.benchmark) != $($Row.benchmark)" }
    if ([string]$State.corruption   -ne [string]$Row.corruption)   { $issues += "corruption $($State.corruption) != $($Row.corruption)" }
    if ([string]$State.ood_dataset  -ne [string]$Row.ood_dataset)  { $issues += "ood_dataset $($State.ood_dataset) != $($Row.ood_dataset)" }
    if ([int]$State.severity        -ne [int]$Row.severity)        { $issues += "severity $($State.severity) != $($Row.severity)" }
    if ([int]$State.num_ex          -ne [int]$Row.num_id)          { $issues += "num_ex $($State.num_ex) != $($Row.num_id)" }
    if ([int]$State.num_ood         -ne [int]$Row.num_ood)         { $issues += "num_ood $($State.num_ood) != $($Row.num_ood)" }

    $wantSeed = [int]$script:Integrity.protocol.doco_config.rng_seed
    if ([int]$State.seed -ne $wantSeed) { $issues += "seed $($State.seed) != $wantSeed" }

    $wantBatch   = [int]$script:Integrity.protocol.doco_config.batch_size
    $wantBatches = [int][math]::Floor(([int]$Row.num_id + [int]$Row.num_ood) / $wantBatch)
    if ([int]$State.batches -ne $wantBatches) { $issues += "batches $($State.batches) != $wantBatches" }

    return $issues
}

function Get-StreamDetail {
    param($Row)

    $id       = $Row.combo_id
    $stateP   = Join-Path $RunsDir  ("{0}_state.json" -f $id)
    $cacheP   = Join-Path $CacheDir ("{0}_cache.npz"  -f $id)
    $metaP    = Join-Path $CacheDir ("{0}_meta.jsonl" -f $id)
    $promptsP = Join-Path $CacheDir ("{0}_prompts.npy" -f $id)

    $hasCache = Test-Path -LiteralPath $cacheP
    $hasMeta  = Test-Path -LiteralPath $metaP

    if (-not (Test-Path -LiteralPath $stateP)) {
        if ($hasCache -or $hasMeta) {
            return [pscustomobject]@{ Status='partial'; Reason='cache/meta ada tetapi state.json belum ada (stream terputus)'; State=$null; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
        }
        return [pscustomobject]@{ Status='pending'; Reason=''; State=$null; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
    }

    $state = $null
    try { $state = (Get-Content -LiteralPath $stateP -Raw -ErrorAction Stop | ConvertFrom-Json) } catch { }
    if ($null -eq $state) {
        return [pscustomobject]@{ Status='partial'; Reason='state.json belum terbaca (masih/telah ditulis)'; State=$null; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
    }
    if (-not ($hasCache -and $hasMeta)) {
        return [pscustomobject]@{ Status='invalid'; Reason='state.json ada tetapi cache/meta hilang'; State=$state; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
    }

    $issues = Test-StateProtocol -Row $Row -State $state
    if ($issues.Count -gt 0) {
        return [pscustomobject]@{ Status='invalid'; Reason=($issues -join '; '); State=$state; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
    }

    $reason = ''
    if (-not (Test-Path -LiteralPath $promptsP)) { $reason = 'prompts.npy hilang (state prompt tidak tersimpan)' }
    return [pscustomobject]@{ Status='complete'; Reason=$reason; State=$state; Cache=$cacheP; Meta=$metaP; Prompts=$promptsP }
}

function Get-StreamStatusMap {
    param([array]$Rows, [switch]$OnlyKnownNew)
    $map = @{}
    foreach ($r in $Rows) {
        if ($OnlyKnownNew -and $script:Completed.ContainsKey($r.combo_id)) {
            $map[$r.combo_id] = [pscustomobject]@{ Status='complete'; Reason=''; State=$null; Cache=$null; Meta=$null; Prompts=$null }
            continue
        }
        $d = Get-StreamDetail -Row $r
        $map[$r.combo_id] = $d
        if ($d.Status -eq 'complete') { $script:Completed[$r.combo_id] = $true }
    }
    return $map
}

function Get-StatusCounts {
    param([array]$Rows, [hashtable]$Map)
    $c = @{ complete=0; pending=0; partial=0; invalid=0 }
    foreach ($r in $Rows) {
        $d = $Map[$r.combo_id]
        if ($d -and $c.ContainsKey($d.Status)) { $c[$d.Status]++ }
    }
    return $c
}

# ---------------------------------------------------------------------------
# Pendaftaran hasil stream (progress + event disimpan tiap stream)
# ---------------------------------------------------------------------------
function Register-Completion {
    param([hashtable]$Doc, $Row, $Detail, [double]$WallS, [string]$PassTag)

    $state   = $Detail.State
    $issues  = Test-StateProtocol -Row $Row -State $state
    $entry   = @{
        status        = 'complete'
        completed_at  = (Get-Date -Format o)
        pass          = $PassTag
        wall_s        = [math]::Round($WallS, 1)
        run_s         = [double]$state.run_s
        build_s       = [double]$state.build_s
        peak_mib      = [double]$state.peak_mib
        batches       = [int]$state.batches
        state_ts      = [string]$state.timestamp
        prompts_saved = (Test-Path -LiteralPath $Detail.Prompts)
        cache_sha256  = (Get-Sha256 $Detail.Cache)
        meta_sha256   = (Get-Sha256 $Detail.Meta)
        protocol      = @{
            corruption = [string]$state.corruption
            severity   = [int]$state.severity
            benchmark  = [string]$state.benchmark
            ood        = [string]$state.ood_dataset
            num_ex     = [int]$state.num_ex
            num_ood    = [int]$state.num_ood
            seed       = [int]$state.seed
        }
    }

    if ($issues.Count -gt 0) {
        $entry.status = 'invalid'
        $entry.error  = 'protokol tidak cocok: ' + ($issues -join '; ')
        Write-Host ("[INVALID] {0} -- {1} (BUKAN complete)" -f $Row.combo_id, $entry.error) -ForegroundColor Red
    } else {
        Write-Host ("[COMPLETE] {0}  wall={1:n0}s  ({2})" -f $Row.combo_id, $WallS, $PassTag) -ForegroundColor Green
        if ($Detail.Reason) { Write-Host ("           catatan: {0}" -f $Detail.Reason) -ForegroundColor Yellow }
    }

    $Doc.streams[$Row.combo_id] = $entry
    Save-ProgressDoc $Doc
    Write-Event -Event $entry.status -Data @{
        combo_id = $Row.combo_id; pass = $PassTag; wall_s = [math]::Round($WallS, 1)
        run_s = [math]::Round([double]$state.run_s, 1); batches = [int]$state.batches
    }
}

function Register-Failure {
    param([hashtable]$Doc, $Row, [string]$Error, [string]$Source, [string]$PassTag, [int]$ExitCode)

    $attempts = 1
    if ($Doc.streams.ContainsKey($Row.combo_id)) {
        $prev = $Doc.streams[$Row.combo_id]
        if ($prev -and $prev.ContainsKey('attempts')) { $attempts = [int]$prev.attempts + 1 }
    }

    $Doc.streams[$Row.combo_id] = @{
        status       = 'failed'
        failed_at    = (Get-Date -Format o)
        pass         = $PassTag
        attempts     = $attempts
        error        = $Error
        error_source = $Source
        exit_code    = $ExitCode
    }
    Save-ProgressDoc $Doc
    Write-Event -Event 'stream_failed' -Data @{
        combo_id=$Row.combo_id; pass=$PassTag; source=$Source; exit_code=$ExitCode; attempts=$attempts
    }

    $oneLine = ($Error -replace '\s+', ' ')
    if ($oneLine.Length -gt 160) { $oneLine = $oneLine.Substring(0, 160) + ' ...' }
    Write-Host ("[FAILED] {0} -- {1} ({2})" -f $Row.combo_id, $oneLine, $Source) -ForegroundColor Red
}

function Get-LogTail {
    param([string]$Path, [int]$Lines = 15)
    if (-not (Test-Path -LiteralPath $Path)) { return '' }
    try { return ((Get-Content -LiteralPath $Path -Tail $Lines -ErrorAction Stop) -join "`n").Trim() } catch { return '' }
}

function Get-PassErrorsFromSummary {
    # run_audit.py menyimpan {combo_id, error} untuk stream yang exception-nya
    # ditangkapnya sendiri (lihat run_audit.py baris 299-304 dan 307-316).
    param([string]$SummaryPath)
    $map = @{}
    if (-not (Test-Path -LiteralPath $SummaryPath)) { return $map }
    try {
        $sum = Get-Content -LiteralPath $SummaryPath -Raw | ConvertFrom-Json
        foreach ($r in @($sum.results)) {
            if ([string]$r.status -eq 'error') { $map[$r.combo_id] = [string]$r.error }
        }
    } catch { }
    return $map
}

# ---------------------------------------------------------------------------
# Preflight sumber daya / blocker dataset
# ---------------------------------------------------------------------------
# Pemetaan path di bawah adalah salinan persis dari imagenet\octta_data.py
# baris 60-83 (IMAGENETC_OOD_DATASET_CONFIG / LAION_OOD_DATASET_CONFIG) dan
# baris 113-127 (_resolve_eval_layout). Dipakai HANYA untuk melaporkan blocker;
# stream yang path-nya hilang tetap dicoba dan dicatat FAILED oleh run_audit.py.
$OodImgNetC = @{
    'places365'         = @{ comp = 'PLACES365-C';         sub = 'val_256' }
    'inaturalist'       = @{ comp = 'iNaturalist-C';       sub = 'images' }
    'sun'               = @{ comp = 'SUN-C';               sub = 'images' }
    'textures'          = @{ comp = 'Textures-C';          sub = 'images' }
    'ninco_ood_classes' = @{ comp = 'NINCO_OOD_classes-C'; sub = 'images' }
    'ssb-hard'          = @{ comp = 'SSB-Hard-C';          sub = 'images' }
}
$OodLaionC = @{
    'places365'         = 'Places365-L-6k'
    'inaturalist'       = 'iNaturalist-L-6k'
    'sun'               = 'SUN-L-6k'
    'textures'          = 'Textures-L-6k'
    'ninco_ood_classes' = 'NINCO_OOD_classes-L-6k'
    'ssb-hard'          = 'SSB-Hard-L-6k'
}

function Get-DataPaths {
    param($Row)
    if ($Row.benchmark -eq 'imagenet_c') {
        $id = Join-Path $DataDir ("ImageNet-C\{0}\{1}" -f $Row.corruption, $Row.severity)
        $e = $OodImgNetC[$Row.ood_dataset]
        $ood = Join-Path $DataDir ("{0}\{1}\{2}" -f $e.comp, $Row.corruption, $Row.severity)
        if ($e.sub) { $ood = Join-Path $ood $e.sub }
    } else {
        $id = Join-Path $DataDir ("ImageNet-LAION-5K\{0}\intensity_level_{1}" -f $Row.corruption, $Row.severity)
        $ood = Join-Path $DataDir ("{0}\{1}\intensity_level_{2}" -f $OodLaionC[$Row.ood_dataset], $Row.corruption, $Row.severity)
    }
    return @{ id = $id; ood = $ood }
}

function Test-DirUsable {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        $first = @(Get-ChildItem -LiteralPath $Path -Force -ErrorAction Stop | Select-Object -First 1)
        return ($first.Count -gt 0)
    } catch { return $false }
}

function Get-DataBlockers {
    param([array]$Rows, [hashtable]$Map)
    $blockers = @()
    foreach ($r in $Rows) {
        if ($Map -and $Map[$r.combo_id] -and $Map[$r.combo_id].Status -eq 'complete') { continue }
        $p = Get-DataPaths -Row $r
        $idOk  = Test-DirUsable $p.id
        $oodOk = Test-DirUsable $p.ood
        if (-not ($idOk -and $oodOk)) {
            $blockers += [pscustomobject]@{
                combo_id = $r.combo_id
                missing_id = (-not $idOk); missing_ood = (-not $oodOk)
                id_path = $p.id; ood_path = $p.ood
            }
        }
    }
    return $blockers
}

function Get-StorageReport {
    param([array]$Rows, [hashtable]$Map)
    $bytes = [int64]0; $n = 0
    foreach ($r in $Rows) {
        $d = $Map[$r.combo_id]
        if (-not $d -or $d.Status -ne 'complete') { continue }
        $bytes += [int64](Get-FileLen $d.Cache) + [int64](Get-FileLen $d.Meta) + [int64](Get-FileLen $d.Prompts)
        $n++
    }
    # Default 97 MB bila belum ada stream complete (ukuran nyata 12 artefak pertama).
    $perStream = if ($n -gt 0) { [int64]($bytes / $n) } else { [int64](97MB) }
    $pending   = @($Rows | Where-Object { -not $Map[$_.combo_id] -or $Map[$_.combo_id].Status -ne 'complete' }).Count
    $free = [int64]0
    try { $free = [int64](New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($CacheDir))).AvailableFreeSpace } catch { }
    return [pscustomobject]@{
        per_stream_mb = [math]::Round($perStream / 1MB, 1)
        pending       = $pending
        needed_gb     = [math]::Round(($perStream * [double]$pending) / 1GB, 2)
        free_gb       = [math]::Round($free / 1GB, 2)
    }
}

function Get-GpuReport {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
    try {
        # 2>&1 lalu disaring: PowerShell 5.1 mengubah redirect stderr menjadi
        # error record yang mematikan bila $ErrorActionPreference = Stop.
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $line = & nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1 |
            Where-Object { $_ -is [string] } | Select-Object -First 1
        $ErrorActionPreference = $prevEap
        if (-not $line) { return $null }
        $p = $line -split ','
        return [pscustomobject]@{
            name  = $p[0].Trim()
            total = [int](($p[1] -replace '[^\d]', ''))
            used  = [int](($p[2] -replace '[^\d]', ''))
        }
    } catch { return $null }
}

function Get-OtherAuditProcess {
    try {
        return @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop |
            Where-Object { $_.CommandLine -and $_.CommandLine -like '*run_audit.py*' })
    } catch { return @() }
}

function Get-Eta {
    param([array]$Rows, [hashtable]$Map, [hashtable]$Doc)

    $pending = @($Rows | Where-Object { -not $Map[$_.combo_id] -or $Map[$_.combo_id].Status -ne 'complete' }).Count

    # 1) pengamatan sesi berjalan (wall time antar stream) -- paling akurat
    $walls = @()
    if ($Doc -and $Doc.streams) {
        foreach ($k in $Doc.streams.Keys) {
            $s = $Doc.streams[$k]
            if ($s.status -eq 'complete' -and $s.ContainsKey('wall_s') -and $s.wall_s) { $walls += [double]$s.wall_s }
        }
    }
    $avg = 0.0; $source = ''
    if ($walls.Count -gt 0) {
        $avg = ($walls | Measure-Object -Average).Average
        $source = 'pengamatan sesi'
    } else {
        # 2) fallback: run_s + build_s dari state.json + margin pemuatan data
        #    (build_instrumented_loader tidak diukur run_audit.py)
        $runs = @()
        foreach ($r in $Rows) {
            $d = $Map[$r.combo_id]
            if ($d -and $d.Status -eq 'complete' -and $d.State) {
                $runs += ([double]$d.State.run_s + [double]$d.State.build_s)
            }
        }
        if ($runs.Count -gt 0) { $avg = ($runs | Measure-Object -Average).Average + 30 } else { $avg = 300.0 }
        $source = 'rata-rata run_s+build_s dari state.json (+30s margin)'
    }

    $remainS = [int64]([math]::Round($avg * $pending))
    return [pscustomobject]@{
        pending        = $pending
        avg_s          = [math]::Round($avg, 0)
        avg_source     = $source
        remaining_text = (Format-Duration $remainS)
        finish_at      = if ($pending -gt 0) { (Get-Date).AddSeconds([double]$remainS).ToString('yyyy-MM-dd HH:mm') } else { '-' }
    }
}

# ---------------------------------------------------------------------------
# Integritas artefak lama (native routing & continual state tidak boleh berubah)
# ---------------------------------------------------------------------------
function Sync-CompletedHashes {
    param([hashtable]$Doc, [array]$Rows, [hashtable]$Map, [switch]$Verify)

    $mismatch = @()
    foreach ($r in $Rows) {
        $d = $Map[$r.combo_id]
        if (-not $d -or $d.Status -ne 'complete') { continue }

        $recorded = $null
        if ($Doc.streams.ContainsKey($r.combo_id)) {
            $e = $Doc.streams[$r.combo_id]
            if ($e.ContainsKey('cache_sha256') -and $e.cache_sha256) { $recorded = [string]$e.cache_sha256 }
        }
        $integrity = $null
        if ($script:Integrity.hashes.ContainsKey($r.combo_id)) {
            $integrity = [string]$script:Integrity.hashes[$r.combo_id].cache_sha256
        }

        $baseline = if ($recorded) { $recorded } else { $integrity }
        $current = $null
        if ($Verify -or (-not $baseline)) { $current = Get-Sha256 $d.Cache }

        if ($baseline -and $current -and ($current -ne $baseline)) {
            $mismatch += [pscustomobject]@{
                combo_id = $r.combo_id; expected = $baseline; actual = $current
                source = $(if ($recorded) { 'progress.json' } else { 'audit_integrity.json' })
            }
        }

        $haveRecord = $Doc.streams.ContainsKey($r.combo_id) -and $Doc.streams[$r.combo_id].ContainsKey('cache_sha256') -and $Doc.streams[$r.combo_id].cache_sha256
        if (-not $haveRecord) {
            $Doc.streams[$r.combo_id] = @{
                status       = 'complete'
                completed_at = if ($d.State) { [string]$d.State.timestamp } else { '' }
                pass         = 'artifact-reconcile'
                cache_sha256 = $(if ($current) { $current } else { Get-Sha256 $d.Cache })
                meta_sha256  = (Get-Sha256 $d.Meta)
                batches      = [int]$d.State.batches
                protocol     = @{
                    corruption = [string]$d.State.corruption
                    severity   = [int]$d.State.severity
                    benchmark  = [string]$d.State.benchmark
                    ood        = [string]$d.State.ood_dataset
                    num_ex     = [int]$d.State.num_ex
                    num_ood    = [int]$d.State.num_ood
                    seed       = [int]$d.State.seed
                }
            }
        }
    }
    return $mismatch
}

function Get-GitTrackedChanges {
    # Kontrak: selalu mengembalikan objek {Ok, Changes, Reason}. Return @() kosong
    # TIDAK dipakai karena PowerShell meng-unroll array kosong menjadi $null.
    $mk = { param($ok, $changes, $reason) [pscustomobject]@{ Ok = $ok; Changes = @($changes); Reason = $reason } }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { return (& $mk $false @() 'git tidak ada di PATH') }
    try {
        # 2>&1 lalu disaring ke string: PowerShell 5.1 mengubah redirect stderr
        # menjadi error record yang terminating bila $ErrorActionPreference = Stop.
        # "?? path" (untracked) dibuang memakai StartsWith, BUKAN -notlike '??*'
        # karena '?' adalah wildcard 1 karakter di PowerShell.
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $out = & git -C $Repo status --porcelain 2>&1
        $gitExit = $LASTEXITCODE
        $ErrorActionPreference = $prevEap
        if ($gitExit -ne 0) {
            return (& $mk $false @() ('git status --porcelain exit ' + $gitExit))
        }
        $filtered = @($out | Where-Object { $_ -is [string] -and -not $_.StartsWith('??') })
        return (& $mk $true $filtered '')
    } catch {
        return (& $mk $false @() $_.Exception.Message)
    }
}

# ---------------------------------------------------------------------------
# PASS: satu proses python yang menjalankan seluruh stream satu benchmark
# secara berurutan (resume di dalamnya dilakukan run_audit.py --resume).
# ---------------------------------------------------------------------------
function Start-AuditPass {
    param([hashtable]$Doc, [array]$Rows, [string]$Bench, [int]$PassNo)

    $stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
    $tag     = '{0}#pass{1}' -f $Bench, $PassNo
    $stdout  = Join-Path $LogDir ('{0}_pass{1}_{2}.stdout.log' -f $Bench, $PassNo, $stamp)
    $stderr  = Join-Path $LogDir ('{0}_pass{1}_{2}.stderr.log' -f $Bench, $PassNo, $stamp)
    $summary = Join-Path $RunsDir 'audit_summary.json'
    $sumCopy = Join-Path $SummaryDir ('audit_summary_{0}_{1}.json' -f $Bench, $stamp)

    # Flag diambil 1:1 dari `run_audit.py --help`:
    #   --resume  --benchmark {imagenet_c,laion_c,all}
    #   --output-dir  --cache-dir   (semua keluaran paksa ke root D)
    $argString = '-u "' + $RunAuditPy + '" --resume --benchmark ' + $Bench +
        ' --output-dir "' + $RunsDir + '" --cache-dir "' + $CacheDir + '"'

    Write-Host ''
    Write-Host ('[PASS] {0}  attempt {1}' -f $Bench, $PassNo) -ForegroundColor Cyan
    Write-Host ('       cmd  : {0} {1}' -f $Python, $argString)
    Write-Host ('       log  : {0}' -f $stdout)
    Write-Host '       catatan: satu proses python untuk seluruh stream benchmark ini;'
    Write-Host '                prompt state + history KMeans tidak pernah dipotong antar stream.'

    $passStart = Get-Date
    # Hanya stream milik benchmark pass ini yang boleh dinilai oleh pass ini.
    $benchRows = @($Rows | Where-Object { $_.benchmark -eq $Bench })
    $before    = Get-StreamStatusMap -Rows $benchRows
    $beforeComplete = @{}
    foreach ($k in $before.Keys) { if ($before[$k].Status -eq 'complete') { $beforeComplete[$k] = $true } }

    $proc = $null
    try {
        $proc = Start-Process -FilePath $Python -ArgumentList $argString `
            -WorkingDirectory $AuditDir `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
            -NoNewWindow -PassThru
    } catch {
        Write-Host ('[ERROR] Gagal menjalankan proses python: {0}' -f $_.Exception.Message) -ForegroundColor Red
        return @{ Tag=$tag; ExitCode=-1; Killed='launch_failed'; New=@(); Failed=@(); Pending=@(); Stdout=$stdout; Stderr=$stderr; Started=$passStart }
    }
    # PowerShell 5.1: tanpa menyentuh .Handle sejak awal, ExitCode tidak pernah
    # terisi pada objek hasil Start-Process -PassThru (diuji: selalu kosong).
    $null = $proc.Handle

    $known          = @{}
    foreach ($k in $beforeComplete.Keys) { $known[$k] = $true }
    $newIds         = @()
    $lastActivity   = Get-Date
    $lastSignature  = ''
    $lastStatusLine = Get-Date
    $lastCompleteAt = $passStart
    $killed         = $null

    while (-not $proc.HasExited) {
        Start-Sleep -Seconds $PollSeconds

        # 1) deteksi stream baru selesai (state.json valid = atomik, ditulis
        #    run_audit SETELAH cache dan meta, jadi tiga-tiganya sudah utuh)
        $fresh = @{}
        foreach ($r in $benchRows) {
            if ($known.ContainsKey($r.combo_id)) { continue }
            $d = Get-StreamDetail -Row $r
            if ($d.Status -eq 'complete' -or $d.Status -eq 'invalid') { $fresh[$r.combo_id] = $d }
        }
        foreach ($r in $benchRows) {
            if ($known.ContainsKey($r.combo_id)) { continue }
            if (-not $fresh.ContainsKey($r.combo_id)) { continue }
            $known[$r.combo_id] = $true
            $newIds += $r.combo_id
            $wall = ((Get-Date) - $lastCompleteAt).TotalSeconds
            $lastCompleteAt = Get-Date
            Register-Completion -Doc $Doc -Row $r -Detail $fresh[$r.combo_id] -WallS $wall -PassTag $tag
        }

        # 2) tanda aktivitas -> deteksi hang
        $sig = '{0}|{1}|{2}' -f $newIds.Count, (Get-FileLen $stdout), (Get-FileLen $stderr)
        if ($sig -ne $lastSignature) { $lastSignature = $sig; $lastActivity = Get-Date }

        if ($IdleTimeoutMin -gt 0 -and ((Get-Date) - $lastActivity).TotalMinutes -ge $IdleTimeoutMin) {
            $killed = 'idle timeout {0} menit tanpa progres dan tanpa output' -f $IdleTimeoutMin
            Write-Host ('[KILL] {0}' -f $killed) -ForegroundColor Red
            try { $proc.Kill() } catch { }
            break
        }

        # 3) heartbeat tiap 5 menit
        if (((Get-Date) - $lastStatusLine).TotalMinutes -ge 5) {
            $lastStatusLine = Get-Date
            $inFlight = $null
            foreach ($r in $benchRows) { if (-not $known.ContainsKey($r.combo_id)) { $inFlight = $r.combo_id; break } }
            Write-Host ('[RUN ] {0}  selesai di pass ini: {1}  in-flight: {2}  elapsed {3}' -f `
                $Bench, $newIds.Count, $inFlight, (Format-Duration ([int64]((Get-Date) - $passStart).TotalSeconds))) -ForegroundColor DarkGray
        }
    }

    try { $proc.WaitForExit() } catch { }
    $exit = -1
    try {
        $raw = $proc.ExitCode
        if ($null -eq $raw) { $exit = -1 } else { $exit = [int]$raw }
    } catch { $exit = -1 }
    $passEnd = Get-Date

    # Stream yang selesai di antara dua polling terakhir tetap dicatat di sini.
    $late = @{}
    foreach ($r in $benchRows) {
        if ($known.ContainsKey($r.combo_id)) { continue }
        $d = Get-StreamDetail -Row $r
        if ($d.Status -eq 'complete' -or $d.Status -eq 'invalid') { $late[$r.combo_id] = $d }
    }
    foreach ($r in $benchRows) {
        if ($known.ContainsKey($r.combo_id)) { continue }
        if (-not $late.ContainsKey($r.combo_id)) { continue }
        $known[$r.combo_id] = $true
        $newIds += $r.combo_id
        Register-Completion -Doc $Doc -Row $r -Detail $late[$r.combo_id] -WallS ((Get-Date) - $lastCompleteAt).TotalSeconds -PassTag $tag
    }
    $lastCompleteAt = Get-Date

    # Simpan ringkasan milik run_audit sebelum pass berikutnya menimpanya
    if ((Test-Path -LiteralPath $summary) -and ((Get-Item -LiteralPath $summary).LastWriteTime -ge $passStart)) {
        try { Copy-Item -LiteralPath $summary -Destination $sumCopy -Force } catch { }
    }
    $summaryErrors = @{}
    if (Test-Path -LiteralPath $sumCopy) { $summaryErrors = Get-PassErrorsFromSummary -SummaryPath $sumCopy }
    else { $summaryErrors = Get-PassErrorsFromSummary -SummaryPath $summary }

    # Baris "Running: <combo_id>" adalah stream terakhir yang disentuh proses python
    $lastRunning = $null
    if (Test-Path -LiteralPath $stdout) {
        $m = Select-String -LiteralPath $stdout -Pattern '^Running: (\S+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($m) { $lastRunning = $m.Matches[0].Groups[1].Value }
    }

    # 3) klasifikasi stream yang belum complete setelah pass ini
    $after = Get-StreamStatusMap -Rows $benchRows
    $failedIds = @(); $pendingAfter = @()
    foreach ($r in $benchRows) {
        $id = $r.combo_id
        if ($beforeComplete.ContainsKey($id)) { continue }   # sudah complete sebelum pass
        $st = $after[$id].Status
        if ($st -eq 'complete') { continue }

        if ($st -eq 'invalid') {
            $failedIds += $id
            Register-Failure -Doc $Doc -Row $r -Error $after[$id].Reason -Source 'protocol_validation' -PassTag $tag -ExitCode $exit
            continue
        }

        if ($exit -eq 0) {
            # Pass selesai normal -> semua stream pending sudah dicoba run_audit
            # dan tidak menghasilkan artefak lengkap.
            $err = 'stream tidak menghasilkan artefak lengkap (cache+meta+state)'
            $src = 'artefak'
            if ($summaryErrors.ContainsKey($id)) { $err = $summaryErrors[$id]; $src = 'run_audit.py:audit_summary' }
            else {
                $tail = Get-LogTail -Path $stderr -Lines 12
                if (-not $tail) { $tail = Get-LogTail -Path $stdout -Lines 12 }
                if ($tail) { $err = "tanpa artefak lengkap.`n--- tail log ---`n$tail"; $src = 'log' }
            }
            $failedIds += $id
            Register-Failure -Doc $Doc -Row $r -Error $err -Source $src -PassTag $tag -ExitCode $exit
        } elseif ($lastRunning -eq $id) {
            # Pass crash/killed tepat di stream ini
            $why = if ($killed) { $killed } else { 'proses python keluar (exit {0}) saat stream ini berjalan' -f $exit }
            $tail = Get-LogTail -Path $stderr -Lines 15
            if (-not $tail) { $tail = Get-LogTail -Path $stdout -Lines 15 }
            $failedIds += $id
            Register-Failure -Doc $Doc -Row $r -Error ("{0}`n--- tail log ---`n{1}" -f $why, $tail) `
                -Source $(if ($killed) { 'killed' } else { 'process_crash' }) -PassTag $tag -ExitCode $exit
        } else {
            # Belum tersentuh sama sekali -> tetap pending, akan dicoba di pass berikut
            $pendingAfter += $id
        }
    }

    $passRec = @{
        tag          = $tag
        started      = $passStart.ToString('o')
        ended        = $passEnd.ToString('o')
        exit_code    = $exit
        killed       = $killed
        new_complete = $newIds
        failed       = $failedIds
        still_pending = $pendingAfter
        stdout       = $stdout
        stderr       = $stderr
        summary_copy = $sumCopy
    }
    if (-not $Doc.passes) { $Doc.passes = @() }
    $Doc.passes += , $passRec
    if ($Doc.passes.Count -gt 100) { $Doc.passes = @($Doc.passes | Select-Object -Last 100) }
    Save-ProgressDoc $Doc
    Write-Event -Event 'pass_end' -Data @{
        pass=$tag; exit_code=$exit; new_complete=$newIds.Count; failed=$failedIds.Count
        still_pending=$pendingAfter.Count; seconds=[math]::Round(($passEnd - $passStart).TotalSeconds, 0)
    }

    Write-Host ('[PASS] {0} selesai: exit={1}, baru complete={2}, gagal={3}, masih pending={4}' -f `
        $tag, $exit, $newIds.Count, $failedIds.Count, $pendingAfter.Count) -ForegroundColor Cyan

    return $passRec
}

# ---------------------------------------------------------------------------
# MODE: Progress (default)
# ---------------------------------------------------------------------------
function Show-Progress {
    $rows = Get-Manifest
    $script:Rows = $rows
    $map = Get-StreamStatusMap -Rows $rows
    $counts = Get-StatusCounts -Rows $rows -Map $map
    $doc = Load-ProgressDoc
    $blockers = Get-DataBlockers -Rows $rows -Map $map
    $storage = Get-StorageReport -Rows $rows -Map $map
    $eta = Get-Eta -Rows $rows -Map $map -Doc $doc
    $gpu = Get-GpuReport

    $ic = @(Get-RowsForBench 'imagenet_c')
    $lc = @(Get-RowsForBench 'laion_c')
    $icDone = @($ic | Where-Object { $map[$_.combo_id].Status -eq 'complete' }).Count
    $lcDone = @($lc | Where-Object { $map[$_.combo_id].Status -eq 'complete' }).Count

    $failedDoc = 0; $invalidDoc = 0
    if ($doc -and $doc.streams) {
        foreach ($k in $doc.streams.Keys) {
            if ($doc.streams[$k].status -eq 'failed')   { $failedDoc++ }
            if ($doc.streams[$k].status -eq 'invalid')  { $invalidDoc++ }
        }
    }

    Write-Host ''
    Write-Host '================ DOCO native KMeans routing audit -- PROGRESS ================' -ForegroundColor Cyan
    Write-Host ('Manifest      : {0} kondisi (imagenet_c {1} / laion_c {2})' -f $rows.Count, $ic.Count, $lc.Count)
    Write-Host ('Output root   : {0}   (state/cache/progress/log di sini)' -f $OutputRoot)
    Write-Host ('Repo baseline : {0}   (kode + coverage_matrix + integrity)' -f $AuditDir)
    Write-Host ('COMPLETE      : {0}/{1}  ({2:n1}%)   imagenet_c {3}/{4} | laion_c {5}/{6}' -f `
        $counts.complete, $rows.Count, (100.0 * $counts.complete / $rows.Count), $icDone, $ic.Count, $lcDone, $lc.Count)
    Write-Host ('PENDING       : {0}   PARTIAL (terputus, diulang dari awal): {1}   INVALID: {2}' -f `
        $counts.pending, $counts.partial, ($counts.invalid + $invalidDoc))
    Write-Host ('FAILED tercatat: {0} stream   ->  -Mode Failed untuk detailnya' -f $failedDoc)
    Write-Host ''
    Write-Host ('ESTIMASI      : sisa {0} stream x rata-rata {1}s = {2}' -f $eta.pending, $eta.avg_s, $eta.remaining_text) -ForegroundColor Yellow
    if ($eta.pending -gt 0) {
        Write-Host ('                selesai sekitar {0} setelah START ({1})' -f $eta.finish_at, $eta.avg_source) -ForegroundColor Yellow
    }
    Write-Host ('PENYIMPANAN   : {0} MB/stream, kebutuhan sisa ~{1} GB, free {2} GB di {3}' -f `
        $storage.per_stream_mb, $storage.needed_gb, $storage.free_gb, [System.IO.Path]::GetPathRoot($CacheDir))
    if ($storage.free_gb -lt ($storage.needed_gb + 2)) {
        $short = [math]::Round($storage.needed_gb + 2 - $storage.free_gb, 1)
        Write-Host ('                [BLOCKER] free disk kurang ~{0} GB lagi untuk menyelesaikan sisa stream.' -f $short) -ForegroundColor Red
    }
    if ($gpu) {
        Write-Host ('GPU           : {0} -- terpakai {1}/{2} MiB' -f $gpu.name, $gpu.used, $gpu.total)
        if ($gpu.used -gt 3000) { Write-Host '                [WARNING] masih ada proses lain memakai GPU.' -ForegroundColor Yellow }
    }
    Write-Host ''
    if ($blockers.Count -eq 0) {
        Write-Host 'BLOCKER DATASET: tidak ada (semua path ID/OOD untuk stream yang belum complete ditemukan).' -ForegroundColor Green
    } else {
        Write-Host ('BLOCKER DATASET: {0} stream' -f $blockers.Count) -ForegroundColor Red
        foreach ($b in ($blockers | Select-Object -First 12)) {
            $miss = @()
            if ($b.missing_id)  { $miss += 'ID  : ' + $b.id_path }
            if ($b.missing_ood) { $miss += 'OOD : ' + $b.ood_path + '   (' + $b.combo_id + ')' }
            Write-Host ('  - {0}' -f $b.combo_id) -ForegroundColor Red
            foreach ($m in $miss) { Write-Host ('      {0}' -f $m) -ForegroundColor Red }
        }
        if ($blockers.Count -gt 12) { Write-Host ('  ... dan {0} lainnya' -f ($blockers.Count - 12)) -ForegroundColor Red }
    }

    if (Test-Path -LiteralPath $EventsFile) {
        Write-Host ''
        Write-Host 'EVENT TERAKHIR:' -ForegroundColor DarkGray
        Get-Content -LiteralPath $EventsFile -Tail 5 | ForEach-Object { Write-Host ('  ' + $_) -ForegroundColor DarkGray }
    }
    Write-Host ''
    Write-Host 'Perintah: START/RESUME = -Mode Start | GAGAL = -Mode Failed | BUKTI = -Mode Validate' -ForegroundColor DarkGray
    Write-Host ''
}

# ---------------------------------------------------------------------------
# MODE: Failed
# ---------------------------------------------------------------------------
function Show-Failed {
    $rows = Get-Manifest
    $script:Rows = $rows
    $doc = Load-ProgressDoc
    $map = Get-StreamStatusMap -Rows $rows

    $failed = @(); $invalid = @()
    if ($doc -and $doc.streams) {
        foreach ($k in $doc.streams.Keys) {
            $s = $doc.streams[$k]
            if ($s.status -eq 'failed') { $failed += [pscustomobject]@{ id=$k; s=$s } }
            elseif ($s.status -eq 'invalid') { $invalid += [pscustomobject]@{ id=$k; s=$s } }
        }
    }
    $broken = @($rows | Where-Object { $map[$_.combo_id].Status -eq 'invalid' })

    Write-Host ''
    Write-Host '================ DOCO native KMeans routing audit -- FAILED JOBS =============' -ForegroundColor Cyan

    if (($failed.Count + $invalid.Count + $broken.Count) -eq 0) {
        Write-Host 'Tidak ada job gagal yang tercatat.' -ForegroundColor Green
        Write-Host ''
        return
    }

    if ($failed.Count -gt 0) {
        Write-Host ''
        Write-Host ('FAILED ({0} stream)' -f $failed.Count) -ForegroundColor Red
        foreach ($f in ($failed | Sort-Object { $_.s.failed_at })) {
            $s = $f.s
            Write-Host ('  {0}' -f $f.id) -ForegroundColor Red
            Write-Host ('      gagal pada : {0}   pass: {1}   attempts: {2}   exit: {3}' -f `
                $s.failed_at, $s.pass, $s.attempts, $s.exit_code)
            Write-Host ('      sumber     : {0}' -f $s.error_source)
            $msg = ($s.error -replace "`r", '' -replace "`n", ' | ')
            if ($msg.Length -gt 400) { $msg = $msg.Substring(0, 400) + ' ...' }
            Write-Host ('      error      : {0}' -f $msg) -ForegroundColor Yellow
        }
    }

    if (($invalid.Count + $broken.Count) -gt 0) {
        Write-Host ''
        Write-Host ('INVALID / artefak tidak konsisten (TIDAK dihitung complete): {0}' -f ($invalid.Count + $broken.Count)) -ForegroundColor Red
        $seen = @{}
        foreach ($b in @($invalid + $broken)) {
            if ($seen.ContainsKey($b.id)) { continue }
            $seen[$b.id] = $true
            $reason = if ($b.s -and $b.s.error) { $b.s.error } else { $map[$b.id].Reason }
            Write-Host ('  {0}' -f $b.id) -ForegroundColor Red
            Write-Host ('      {0}' -f $reason) -ForegroundColor Red
        }
    }

    if ($doc -and $doc.passes) {
        $bad = @($doc.passes | Where-Object { $_.exit_code -ne 0 -or $_.killed })
        if ($bad.Count -gt 0) {
            Write-Host ''
            Write-Host ('PASS DENGAN CRASH / KILL ({0})' -f $bad.Count) -ForegroundColor Yellow
            foreach ($p in $bad) {
                Write-Host ('  {0}  exit={1}  killed={2}' -f $p.tag, $p.exit_code, $p.killed)
                Write-Host ('      stdout: {0}' -f $p.stdout)
                Write-Host ('      stderr: {0}' -f $p.stderr)
            }
        }
    }

    Write-Host ''
    Write-Host 'Catatan: stream gagal tidak punya artefak lengkap sehingga otomatis diulang' -ForegroundColor DarkGray
    Write-Host 'oleh -Mode Start. Log per-pass tersimpan di research_integration\' -ForegroundColor DarkGray
    Write-Host 'native_kmeans_failure_audit\progress\logs\ dan ringkasan di progress\summaries\' -ForegroundColor DarkGray
    Write-Host ''
}

# ---------------------------------------------------------------------------
# MODE: Validate -- native routing dan continual state tidak berubah
# ---------------------------------------------------------------------------
function Invoke-Validate {
    $rows = Get-Manifest
    $script:Rows = $rows
    $map = Get-StreamStatusMap -Rows $rows
    $doc = Load-ProgressDoc
    $issues = @()
    $checked = 0
    $hashChecked = 0

    Write-Host ''
    Write-Host '================ VALIDASI: native routing & continual state =================' -ForegroundColor Cyan

    # 1) sumber DOCO asli tidak dimodifikasi
    $gitRes = Get-GitTrackedChanges
    $baseline = $null
    if ($doc -and $doc.baseline -and $doc.baseline.ContainsKey('git_tracked_modified')) {
        $baseline = @($doc.baseline.git_tracked_modified)
    }
    if (-not $gitRes -or -not $gitRes.Ok) {
        $why = 'alasan tidak diketahui'
        if ($gitRes) { $why = $gitRes.Reason }
        Write-Host ('[SKIP] git tidak tersedia ({0}); cek sumber dilewati.' -f $why) -ForegroundColor Yellow
    } elseif ($gitRes.Changes.Count -eq 0) {
        Write-Host '[OK]   tidak ada file sumber ter-track yang dimodifikasi (git status bersih).' -ForegroundColor Green
    } else {
        $newMods = @($gitRes.Changes)
        if ($baseline) { $newMods = @($gitNow | Where-Object { $baseline -notcontains $_ }) }
        if ($newMods.Count -eq 0) {
            Write-Host ('[OK]   perubahan ter-track hanya baseline yang sudah terekam ({0}).' -f $gitNow.Count) -ForegroundColor Green
        } else {
            Write-Host '[FAIL] ada file sumber ter-track yang berubah sejak baseline:' -ForegroundColor Red
            foreach ($m in $newMods) { $issues += "sumber dimodifikasi: $m"; Write-Host ('       ' + $m) -ForegroundColor Red }
        }
    }

    # 2) protokol + bukti artefak per stream yang COMPLETE
    foreach ($r in $rows) {
        $d = $map[$r.combo_id]
        if (-not $d) { continue }
        if ($d.Status -eq 'invalid') { $issues += ('{0}: artefak INVALID -- {1}' -f $r.combo_id, $d.Reason); continue }
        if ($d.Status -ne 'complete') { continue }
        $checked++

        foreach ($i in (Test-StateProtocol -Row $r -State $d.State)) { $issues += ('{0}: {1}' -f $r.combo_id, $i) }
        if (-not (Test-Path -LiteralPath $d.Prompts)) {
            $issues += ('{0}: prompts.npy hilang (state prompt continual tidak tersimpan)' -f $r.combo_id)
        }
        if ($Quick) { continue }

        # 3) bukti routing ada di cache: npz dibuka read-only sebagai zip
        try {
            Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue
            $zip = [System.IO.Compression.ZipFile]::OpenRead($d.Cache)
            $names = @{}
            foreach ($e in $zip.Entries) { $names[$e.FullName] = $e.Length }
            $zip.Dispose()
            foreach ($need in @('raw_cls.npy', 'comp_cls.npy', 'max_cos.npy', 'logits.npy', 'labels.npy', 'preds.npy', 'id_mask.npy', 'paths.npy')) {
                if (-not $names.ContainsKey($need)) { $issues += ('{0}: anggota cache hilang: {1}' -f $r.combo_id, $need) }
            }
            if ($names.ContainsKey('id_mask.npy') -and $names['id_mask.npy'] -lt 200) {
                $issues += ('{0}: id_mask.npy kosong -- keputusan routing native tidak terekam' -f $r.combo_id)
            }
        } catch { $issues += ('{0}: cache tidak bisa dibuka ({1})' -f $r.combo_id, $_.Exception.Message) }

        # 4) sha256 artefak terhadap baseline (audit_integrity.json atau progress.json)
        $expected = $null; $srcName = ''
        if ($doc -and $doc.streams.ContainsKey($r.combo_id) -and $doc.streams[$r.combo_id].ContainsKey('cache_sha256') -and $doc.streams[$r.combo_id].cache_sha256) {
            $expected = [string]$doc.streams[$r.combo_id].cache_sha256; $srcName = 'progress.json'
        } elseif ($script:Integrity.hashes.ContainsKey($r.combo_id)) {
            $expected = [string]$script:Integrity.hashes[$r.combo_id].cache_sha256; $srcName = 'audit_integrity.json'
        }
        if (-not $expected) {
            $issues += ('{0}: belum ada baseline sha256 (jalankan -Mode Start sekali untuk merekam)' -f $r.combo_id)
        } else {
            $hashChecked++
            if ((Get-Sha256 $d.Cache) -ne $expected) {
                $issues += ('{0}: sha256 cache berubah (baseline {1}) -- artefak routing dimodifikasi' -f $r.combo_id, $srcName)
            }
        }
    }

    Write-Host ''
    Write-Host ('[CHECK] {0}/{1} stream COMPLETE diperiksa; {2} stream dicek hash-nya; protokol: rng_seed={3}, batch_size={4}.' -f `
        $checked, $rows.Count, $hashChecked, $script:Integrity.protocol.doco_config.rng_seed, $script:Integrity.protocol.doco_config.batch_size)
    if ($Quick) { Write-Host '[CHECK] mode -Quick: hash dan isi npz dilewati.' -ForegroundColor Yellow }

    if ($issues.Count -eq 0) {
        Write-Host 'RESULT: VALID -- native routing dan continual state tidak berubah.' -ForegroundColor Green
    } else {
        Write-Host ('RESULT: FAILED ({0} masalah)' -f $issues.Count) -ForegroundColor Red
        foreach ($i in ($issues | Select-Object -First 40)) { Write-Host ('  - ' + $i) -ForegroundColor Red }
        if ($issues.Count -gt 40) { Write-Host ('  ... dan {0} lagi' -f ($issues.Count - 40)) -ForegroundColor Red }
    }
    Write-Host ''
}

# ---------------------------------------------------------------------------
# MODE: Start / Resume
# ---------------------------------------------------------------------------
function Invoke-Start {
    Write-Host ''
    Write-Host '================ DOCO native KMeans routing audit -- START / RESUME ==========' -ForegroundColor Cyan

    foreach ($p in @($Python, $RunAuditPy, $CoverageCsv, $IntegrityJson, $DataDir)) {
        if (-not (Test-Path -LiteralPath $p)) { throw ('Prasyarat tidak ada: {0}' -f $p) }
    }
    foreach ($d in @($ProgressDir, $LogDir, $SummaryDir, $RunsDir, $CacheDir)) { New-Dir $d }

    $rows = Get-Manifest
    $script:Rows = $rows

    $doc = Load-ProgressDoc
    if ($null -eq $doc) { $doc = New-ProgressDoc }
    if (-not $doc.streams) { $doc.streams = @{} }
    if (-not $doc.passes)  { $doc.passes  = @() }
    $doc.manifest = @{ source = 'coverage_matrix.csv'; total = $rows.Count; imagenet_c = 90; laion_c = 36 }

    $map = Get-StreamStatusMap -Rows $rows
    $counts = Get-StatusCounts -Rows $rows -Map $map

    if (-not $doc.baseline) {
        $gitBase = Get-GitTrackedChanges
        $doc.baseline = @{ recorded_at = (Get-Date -Format o); git_tracked_modified = @() }
        if ($gitBase -and $gitBase.Ok) { $doc.baseline.git_tracked_modified = @($gitBase.Changes) }
    }

    # 1) artefak lama wajib utuh sebelum stream baru ditambahkan
    if ($SkipHashCheck) {
        Sync-CompletedHashes -Doc $doc -Rows $rows -Map $map | Out-Null
        Write-Host '[PREFLIGHT] verifikasi sha256 DILEWATI (-SkipHashCheck).' -ForegroundColor Yellow
    } else {
        $mismatch = Sync-CompletedHashes -Doc $doc -Rows $rows -Map $map -Verify
        if ($mismatch.Count -gt 0) {
            $lines = @()
            foreach ($m in $mismatch) {
                $lines += '{0}: baseline({1})={2}... sekarang={3}...' -f $m.combo_id, $m.source, $m.expected.Substring(0, 16), $m.actual.Substring(0, 16)
            }
            throw ("Artefak audit berubah sejak baseline -- berhenti sebelum menambah data baru:`n  - " +
                ($lines -join "`n  - ") +
                "`nSelidiki dulu, atau jalankan dengan -SkipHashCheck bila perubahan itu disengaja.")
        }
        Write-Host '[PREFLIGHT] sha256 semua artefak COMPLETE cocok baseline (routing & continual state utuh).' -ForegroundColor Green
    }

    $blockers = Get-DataBlockers -Rows $rows -Map $map
    $storage  = Get-StorageReport -Rows $rows -Map $map
    $eta      = Get-Eta -Rows $rows -Map $map -Doc $doc
    $gpu      = Get-GpuReport

    Write-Host ''
    Write-Host ('[PLAN] COMPLETE {0}/{1} | PENDING {2} | PARTIAL {3} | INVALID {4}' -f `
        $counts.complete, $rows.Count, $counts.pending, $counts.partial, $counts.invalid)
    Write-Host ('[PLAN] estimasi : {0} stream x {1}s = {2}  (selesai sekitar {3})' -f `
        $eta.pending, $eta.avg_s, $eta.remaining_text, $eta.finish_at) -ForegroundColor Yellow
    Write-Host ('[PLAN] disk     : butuh ~{0} GB lagi, free {1} GB' -f $storage.needed_gb, $storage.free_gb)
    Write-Host ('[PLAN] output   : {0}' -f $OutputRoot)
    Write-Host ('                   runs={0} | cache={1} | progress={2}' -f $RunsDir, $CacheDir, $ProgressDir)
    if ($gpu) { Write-Host ('[PLAN] GPU      : {0} ({1} MiB terpakai)' -f $gpu.name, $gpu.used) }

    if ($blockers.Count -gt 0) {
        Write-Host ('[PLAN] BLOCKER DATASET: {0} stream dengan path ID/OOD yang tidak ditemukan:' -f $blockers.Count) -ForegroundColor Red
        foreach ($b in ($blockers | Select-Object -First 10)) {
            if ($b.missing_id)  { Write-Host ('         ID  hilang: {0}' -f $b.id_path) -ForegroundColor Red }
            if ($b.missing_ood) { Write-Host ('         OOD hilang: {0}   ({1})' -f $b.ood_path, $b.combo_id) -ForegroundColor Red }
        }
        Write-Host '         Stream tetap dicoba; bila gagal, error disimpan sebagai FAILED (bukan COMPLETE).' -ForegroundColor Yellow
    }

    $benches = if ($Benchmark -eq 'all') { @('imagenet_c', 'laion_c') } else { @($Benchmark) }
    $plan = @{}
    foreach ($b in $benches) {
        $plan[$b] = @(Get-RowsForBench $b | Where-Object { -not $map[$_.combo_id] -or $map[$_.combo_id].Status -ne 'complete' })
    }
    $totalTodo = 0
    foreach ($b in $benches) { $totalTodo += $plan[$b].Count }

    $others = Get-OtherAuditProcess
    if ($others.Count -gt 0) {
        Write-Host ('[WARN] ada {0} proses run_audit.py lain yang sedang berjalan:' -f $others.Count) -ForegroundColor Yellow
        foreach ($o in $others) { Write-Host ('         PID {0}: {1}' -f $o.ProcessId, $o.CommandLine) -ForegroundColor Yellow }
    }

    Save-ProgressDoc $doc

    if ($DryRun) {
        Write-Host ''
        Write-Host ('[DRYRUN] tidak ada proses benchmark yang dijalankan. Akan diproses {0} stream:' -f $totalTodo) -ForegroundColor Yellow
        foreach ($b in $benches) { Write-Host ('   {0}: {1} stream' -f $b, $plan[$b].Count) }
        if ($totalTodo -eq 0) { Write-Host '   semuanya sudah COMPLETE.' -ForegroundColor Green }
        Write-Host ''
        Write-Host '[DRYRUN] SEMUA keluaran baru mengarah ke D (repo C tidak ditulis):' -ForegroundColor Yellow
        foreach ($b in $benches) {
            Write-Host ('   "{0}" -u "{1}" --resume --benchmark {2}' -f $Python, $RunAuditPy, $b)
            Write-Host ('       --output-dir "{0}"' -f $RunsDir)
            Write-Host ('       --cache-dir  "{0}"' -f $CacheDir)
        }
        Write-Host ('   progress : {0}' -f $ProgressFile)
        Write-Host ('   log pass : {0}' -f $LogDir)
        Write-Host ('   ringkasan: {0}' -f $SummaryDir)
        Write-Host ('   dataset  : {0} (hanya dibaca)' -f $DataDir)
        Write-Host ''
        return
    }

    if ($totalTodo -eq 0) {
        Write-Host ''
        Write-Host 'Tidak ada stream tersisa -- seluruh manifest COMPLETE.' -ForegroundColor Green
        Write-Host 'Jalankan -Mode Validate untuk membuktikan routing & continual state tidak berubah.' -ForegroundColor Green
        Write-Host ''
        return
    }

    if ($others.Count -gt 0) { throw 'Menolak start: sudah ada proses run_audit.py lain (hindari rebutan GPU).' }
    if ($storage.free_gb -lt $storage.needed_gb) {
        throw ('Free disk ({0} GB) kurang dari kebutuhan sisa stream ({1} GB). Kosongkan dulu ruang di {2}.' -f `
            $storage.free_gb, $storage.needed_gb, [System.IO.Path]::GetPathRoot($CacheDir))
    }
    if ($gpu -and $gpu.used -gt 8000) { Write-Host '[WARN] GPU hampir penuh sebelum start.' -ForegroundColor Yellow }

    Write-Host ''
    Write-Host ('[START] memproses {0} stream dalam {1} pass benchmark.' -f $totalTodo, $benches.Count) -ForegroundColor Cyan

    foreach ($b in $benches) {
        $pendingNow = @($plan[$b] | Where-Object { -not $map[$_.combo_id] -or $map[$_.combo_id].Status -ne 'complete' })
        if ($pendingNow.Count -eq 0) { Write-Host ('[SKIP] {0}: tidak ada stream tersisa.' -f $b) -ForegroundColor Yellow; continue }

        $attempt = 0
        $finished = $false
        while (-not $finished -and $attempt -lt (1 + $MaxPassRetries)) {
            $attempt++
            $pass = Start-AuditPass -Doc $doc -Rows $script:Rows -Bench $b -PassNo $attempt

            $map = Get-StreamStatusMap -Rows $script:Rows
            $left = @($script:Rows | Where-Object {
                $_.benchmark -eq $b -and (-not $map[$_.combo_id] -or $map[$_.combo_id].Status -ne 'complete')
            })

            if ($pass.exit_code -eq 0) {
                $finished = $true
            } elseif ($left.Count -eq 0) {
                $finished = $true
            } elseif ($attempt -lt (1 + $MaxPassRetries)) {
                Write-Host ('[RETRY] {0}: pass keluar dengan exit {1}; sisa {2} stream. Pass berikutnya akan' -f `
                    $b, $pass.exit_code, $left.Count) -ForegroundColor Yellow
                Write-Host '        melewati stream yang sudah COMPLETE dan mengulang stream yang terputus.' -ForegroundColor Yellow
                Start-Sleep -Seconds 5
            }
        }
    }

    if ($RetryFailed) {
        foreach ($b in $benches) {
            $map = Get-StreamStatusMap -Rows $script:Rows
            $left = @($script:Rows | Where-Object {
                $_.benchmark -eq $b -and (-not $map[$_.combo_id] -or $map[$_.combo_id].Status -ne 'complete')
            })
            if ($left.Count -gt 0) {
                Write-Host ('[RETRY-FAILED] pass tambahan untuk {0} ({1} stream).' -f $b, $left.Count) -ForegroundColor Yellow
                Start-AuditPass -Doc $doc -Rows $script:Rows -Bench $b -PassNo (900 + $left.Count) | Out-Null
            }
        }
    }

    # Laporan akhir
    $map = Get-StreamStatusMap -Rows $rows
    $counts = Get-StatusCounts -Rows $rows -Map $map
    $failedDoc = 0
    foreach ($k in $doc.streams.Keys) { if ($doc.streams[$k].status -eq 'failed') { $failedDoc++ } }

    Write-Host ''
    Write-Host '================ RINGKASAN AKHIR ============================================' -ForegroundColor Cyan
    Write-Host ('COMPLETE {0}/{1} | PENDING {2} | PARTIAL {3} | INVALID {4} | FAILED tercatat {5}' -f `
        $counts.complete, $rows.Count, $counts.pending, $counts.partial, $counts.invalid, $failedDoc)
    if (($counts.pending + $counts.partial) -gt 0 -or $failedDoc -gt 0) {
        Write-Host 'Masih ada yang belum selesai. Jalankan ulang -Mode Start untuk melanjutkan' -ForegroundColor Yellow
        Write-Host '(resume otomatis di batas stream), dan -Mode Failed untuk melihat error.' -ForegroundColor Yellow
    } else {
        Write-Host 'Seluruh manifest COMPLETE. Jalankan -Mode Validate untuk verifikasi akhir.' -ForegroundColor Green
    }
    Write-Host ''
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
switch ($Mode) {
    'Progress' { Show-Progress }
    'Failed'   { Show-Failed }
    'Validate' { Invoke-Validate }
    'Start'    { Invoke-Start }
}





