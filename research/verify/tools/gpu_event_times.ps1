# Every NVIDIA display-driver (nvlddmkm) event of the last N days with its time and text.
# Usage: gpu_event_times.ps1 [days]
param([int]$Days = 3)
Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'nvlddmkm'; StartTime = (Get-Date).AddDays(-$Days) } -ErrorAction SilentlyContinue |
    Sort-Object TimeCreated |
    ForEach-Object { "{0:yyyy-MM-dd HH:mm:ss} id={1} {2}" -f $_.TimeCreated, $_.Id, (($_.Properties | Select-Object -First 2 -Skip 1 | ForEach-Object { "$($_.Value)" }) -join ' | ') }
"-- end --"
