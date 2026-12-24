# Runs the QRC grids for one ticker, then the champion step and the DM test.
#   powershell -NoProfile -File handoff\run_ticker.ps1 -Ticker QQQ
#   powershell -NoProfile -File handoff\run_ticker.ps1 -Ticker QQQ -Qubits 10,4 -NoFinal   # split into lanes
#   powershell -NoProfile -File handoff\run_ticker.ps1 -Ticker QQQ -Qubits none      # champion + DM only
# Finished grid configs are skipped, so rerunning the same command resumes.
# The champion step runs only once all four grid files (q10, q8, q6, q4) are complete.
param(
    [Parameter(Mandatory)][ValidateSet('QQQ', 'GLD')][string]$Ticker,
    [string]$Qubits = '10,8,6,4',   # comma list, or 'none' (string so it works with -File)
    [switch]$NoFinal
)
Set-Location (Join-Path $PSScriptRoot '..')
New-Item -ItemType Directory -Force logs | Out-Null
$runner = "logs\runner_$Ticker.log"
function Mark($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -Append -Encoding utf8 $runner }

$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
$env:PYTHONIOENCODING = "utf-8"

$qList = if ($Qubits -eq 'none') { @() } else { $Qubits -split ',' | ForEach-Object { [int]$_.Trim() } }
foreach ($q in $qList) {
    Mark "START grid $Ticker q$q"
    cmd /c "py -3.11 experiment_finance_simulation.py --mode grid --ticker $Ticker --n-qubits $q >> logs\grid_${Ticker}_q$q.log 2>&1"
    Mark "END   grid $Ticker q$q (exit $LASTEXITCODE)"
}
if ($NoFinal) { Mark "DONE (grids only)"; exit 0 }

$incomplete = foreach ($q in 10, 8, 6, 4) {
    $f = "qrc_grid_${Ticker}_q${q}_val.csv"
    $n = if (Test-Path $f) { (Import-Csv $f | Where-Object { $_.val_qlike -ne '' }).Count } else { 0 }
    if ($n -lt 1000) { "q$q ($n/1000)" }
}
if ($incomplete) { Mark "NOT running champion: incomplete grids: $($incomplete -join ', ')"; exit 1 }

Mark "START champion $Ticker"
cmd /c "py -3.11 experiment_finance_simulation.py --mode champion --ticker $Ticker >> logs\champion_$Ticker.log 2>&1"
Mark "END   champion $Ticker (exit $LASTEXITCODE)"
Mark "START dm_test $Ticker"
cmd /c "py -3.11 dm_test.py --ticker $Ticker >> logs\dm_$Ticker.log 2>&1"
Mark "END   dm_test $Ticker (exit $LASTEXITCODE)"
Mark "$Ticker DONE"
