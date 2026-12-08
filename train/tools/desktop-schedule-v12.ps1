# Registers the task "Spectra stems v12" (train/STEMS.md, "v12"): tools/desktop-run-v12.cmd, copied to
# D:\stems-clean\run-v12.cmd, at -At (the owner's start time), then every 30 min for 3 days, and at boot (2 min
# delay, from -At on). The script itself refuses a second trainer, skips finished phases and stops once v12.log
# says "all done".
param([Parameter(Mandatory = $true)][datetime]$At)
Copy-Item D:\stems-clean\spectra\train\tools\desktop-run-v12.cmd D:\stems-clean\run-v12.cmd -Force
$a = New-ScheduledTaskAction -Execute cmd.exe -Argument '/c D:\stems-clean\run-v12.cmd' -WorkingDirectory 'D:\stems-clean'
$once = New-ScheduledTaskTrigger -Once -At $At -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration (New-TimeSpan -Days 3)
$boot = New-ScheduledTaskTrigger -AtStartup
$boot.Delay = 'PT2M'
# Not before -At: a restart earlier in the evening must not start the run while the owner uses the PC.
$boot.StartBoundary = $At.ToString('s')
$p = New-ScheduledTaskPrincipal -UserId Kotatko -LogonType S4U -RunLevel Limited
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -Priority 7 -StartWhenAvailable
try {
  Register-ScheduledTask -TaskName 'Spectra stems v12' -Description 'Spectra own-stems v12 (fine-tune of SpectraGateV11: leads on the vocal melody, 8 s examples), then renders, pages, measurements, MUSDB (train/STEMS.md)' -Action $a -Trigger $once,$boot -Principal $p -Settings $s -ErrorAction Stop | Out-Null
  'registered with the boot trigger'
} catch {
  "boot trigger refused ($($_.Exception.Message)); registering the 30-min repeat alone"
  Register-ScheduledTask -TaskName 'Spectra stems v12' -Action $a -Trigger $once -Principal $p -Settings $s | Out-Null
}
$t = Get-ScheduledTask 'Spectra stems v12'
$i = Get-ScheduledTaskInfo 'Spectra stems v12'
"state {0}, next run {1}, logon {2}" -f $t.State, $i.NextRunTime, $t.Principal.LogonType
"run-v12.cmd matches the repo copy: " + ((Get-FileHash D:\stems-clean\run-v12.cmd).Hash -eq (Get-FileHash D:\stems-clean\spectra\train\tools\desktop-run-v12.cmd).Hash)
"disk free C: {0:N0} GB" -f ((Get-PSDrive C).Free / 1GB)
