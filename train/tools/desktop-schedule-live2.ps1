# Registers the task "Spectra stems live2" (train/STEMS.md, "live2"): tools/desktop-run-live2.cmd, copied to
# D:\stems-clean\run-live2.cmd, now, every 30 min for 3 days, and at boot (2 min delay). The script itself refuses a
# second trainer and skips finished phases.
Copy-Item D:\stems-clean\spectra\train\tools\desktop-run-live2.cmd D:\stems-clean\run-live2.cmd -Force
$a = New-ScheduledTaskAction -Execute cmd.exe -Argument '/c D:\stems-clean\run-live2.cmd' -WorkingDirectory 'D:\stems-clean'
$once = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration (New-TimeSpan -Days 3)
$boot = New-ScheduledTaskTrigger -AtStartup
$boot.Delay = 'PT2M'
$p = New-ScheduledTaskPrincipal -UserId Kotatko -LogonType S4U -RunLevel Limited
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -Priority 7 -StartWhenAvailable
try {
  Register-ScheduledTask -TaskName 'Spectra stems live2' -Description 'Spectra own-stems live2a + live2b (fine-tunes of live1 final), then renders, pages, measurements, MUSDB (train/STEMS.md)' -Action $a -Trigger $once,$boot -Principal $p -Settings $s -ErrorAction Stop | Out-Null
  'registered with the boot trigger'
} catch {
  "boot trigger refused ($($_.Exception.Message)); registering the 30-min repeat alone"
  Register-ScheduledTask -TaskName 'Spectra stems live2' -Action $a -Trigger $once -Principal $p -Settings $s | Out-Null
}
$t = Get-ScheduledTask 'Spectra stems live2'
$i = Get-ScheduledTaskInfo 'Spectra stems live2'
"state {0}, next run {1}, logon {2}" -f $t.State, $i.NextRunTime, $t.Principal.LogonType
"run-live2.cmd matches the repo copy: " + ((Get-FileHash D:\stems-clean\run-live2.cmd).Hash -eq (Get-FileHash D:\stems-clean\spectra\train\tools\desktop-run-live2.cmd).Hash)
"disk free C: {0:N0} GB" -f ((Get-PSDrive C).Free / 1GB)
