# Blocks Windows idle sleep while any experiment python process is running.
# Exits after 30 minutes with no experiment running. Lid-close and manual
# sleep still work (this only stops the idle timer).
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
$log = Join-Path $PSScriptRoot '..\logs\keep_awake.log'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
function Mark($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -Append -Encoding utf8 $log }

[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
Mark "keep-awake ON"
$idleSince = $null
while ($true) {
    $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'experiment_finance_simulation|benchmark_classical|dm_test' }
    if ($running) { $idleSince = $null }
    elseif (-not $idleSince) { $idleSince = Get-Date }
    elseif (((Get-Date) - $idleSince).TotalMinutes -ge 30) { break }
    Start-Sleep -Seconds 60
}
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
Mark "keep-awake OFF (no experiments for 30 min)"
