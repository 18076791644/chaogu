# Register a Windows scheduled task: free daily incremental sync at 15:35 on weekdays.
# The script picks the latest closed trading day automatically.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_daily_sync_task.ps1
$taskName = "DragonHunter_DailySync"
$root = "D:\vibecoding_project\p1\dragon_hunter_pc"
$action = New-ScheduledTaskAction -Execute "D:\conda\python.exe" `
    -Argument "`"$root\src\dh\live\daily_sync.py`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At 15:35
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Force
Write-Host "Registered scheduled task: $taskName (weekdays 15:35)"
