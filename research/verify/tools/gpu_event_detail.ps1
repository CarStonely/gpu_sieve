# Details of NVIDIA display-driver (nvlddmkm) events in a time window, plus how often they occurred in the last 30 days.
# Usage: gpu_event_detail.ps1 "<start>" "<end>"
param([string]$From, [string]$To)
$a = [datetime]$From; $b = [datetime]$To
Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'nvlddmkm'; StartTime = $a; EndTime = $b } -ErrorAction SilentlyContinue |
    ForEach-Object {
        "{0:yyyy-MM-dd HH:mm:ss} id={1} level={2}" -f $_.TimeCreated, $_.Id, $_.LevelDisplayName
        $i = 0
        foreach ($p in $_.Properties) { if ("$($p.Value)".Trim()) { "  property[$i] = $($p.Value)" }; $i++ }
    }
"-- nvlddmkm events in the last 30 days, by day and id --"
Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'nvlddmkm'; StartTime = (Get-Date).AddDays(-30) } -ErrorAction SilentlyContinue |
    Group-Object { "{0:yyyy-MM-dd} id={1}" -f $_.TimeCreated, $_.Id } | Sort-Object Name | ForEach-Object { "{0}  x{1}" -f $_.Name, $_.Count }
"-- end --"
