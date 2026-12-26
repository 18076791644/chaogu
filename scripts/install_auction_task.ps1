# Register a Windows scheduled task: run the auction recorder at 09:14 on weekdays.
# The recorder itself waits until 09:14:50 and exits on non-trading days.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_auction_task.ps1
$taskName = "DragonHunter_AuctionRecorder"
$root = "D:\vibecoding_project\p1\dragon_hunter_pc"
$action = New-ScheduledTaskAction -Execute "D:\conda\python.exe" `
    -Argument "`"$root\src\dh\live\auction_recorder.py`" --wait" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At 09:14
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Force
Write-Host "Registered scheduled task: $taskName (weekdays 09:14)"
