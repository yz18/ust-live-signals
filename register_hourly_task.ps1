# Registers a Windows Task Scheduler job to run run_signal_once.py every hour at :11
# Push alerts work via Windows Toast + Feishu/WeCom/DingTalk Webhooks even without opening a browser!

$TaskName = "USTreasuryHourlySignal"
$PythonExe = "d:\实盘美债交易\.venv\Scripts\python.exe"
$ScriptPath = "d:\实盘美债交易\run_signal_once.py"

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument "`"$ScriptPath`"" -WorkingDirectory "d:\实盘美债交易"
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddHours((Get-Date).Hour + 1).AddMinutes(11) `
    -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 45)
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force
Write-Output "Registered hourly scheduled task '$TaskName' (runs every 1 hour for 45 days)."
