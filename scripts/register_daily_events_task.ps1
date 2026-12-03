# Register QuantboxDailyEvents (Mon-Fri 15:40). Run in elevated PowerShell if needed.
$ErrorActionPreference = "Stop"
$action = New-ScheduledTaskAction `
    -Execute (Join-Path $PSScriptRoot "daily_events_snapshot.bat") `
    -Argument "--enable-scheduled"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 3:40PM
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 20) `
    -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "QuantboxDailyEvents" -Action $action -Trigger $trigger -Settings $settings -Force
Get-ScheduledTask -TaskName "QuantboxDailyEvents" | Format-List TaskName, State
