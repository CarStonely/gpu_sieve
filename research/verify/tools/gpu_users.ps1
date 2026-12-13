# Which processes are using the GPU right now (Windows performance counters, 3 samples one second apart).
# Prints total utilisation per process and engine type, largest first.
$samples = Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 3 -ErrorAction SilentlyContinue
$acc = @{}
foreach ($s in $samples) {
    foreach ($c in $s.CounterSamples) {
        if ($c.CookedValue -gt 0.2 -and $c.InstanceName -match 'pid_(\d+).*engtype_(\w+)') {
            $key = "$($Matches[1])|$($Matches[2])"
            $acc[$key] = [double]$acc[$key] + $c.CookedValue / 3
        }
    }
}
$rows = foreach ($k in $acc.Keys) {
    $procId, $eng = $k.Split('|')
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    [pscustomobject]@{ Percent = [math]::Round($acc[$k], 1); Engine = $eng; Pid = $procId; Name = $p.ProcessName; Title = $p.MainWindowTitle }
}
$rows | Sort-Object Percent -Descending | Format-Table -AutoSize | Out-String -Width 200
nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.gr,power.draw,temperature.gpu --format=csv,noheader
