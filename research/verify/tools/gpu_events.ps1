# Windows event-log entries about the display driver or GPU faults in a time window.
# Usage: gpu_events.ps1 "<start>" "<end>"      e.g. "2026-12-07 17:00" "2026-12-07 18:10"
param([string]$From, [string]$To)
$a = [datetime]$From; $b = [datetime]$To
foreach ($log in 'System', 'Application') {
    Get-WinEvent -FilterHashtable @{ LogName = $log; StartTime = $a; EndTime = $b } -ErrorAction SilentlyContinue |
        Where-Object { $_.ProviderName -match 'nvlddmkm|Display|dxgkrnl|DxgKrnl|Hyper-V|WSL|vmcompute|Docker|Application Error|Windows Error Reporting' -or $_.Message -match 'nvlddmkm|display driver|GPU|LiveKernelEvent' } |
        Sort-Object TimeCreated |
        ForEach-Object { "{0:HH:mm:ss} [{1}] {2} id={3} level={4}: {5}" -f $_.TimeCreated, $log, $_.ProviderName, $_.Id, $_.LevelDisplayName, (($_.Message -replace '\s+', ' ')[0..260] -join '') }
}
"-- end of events --"
