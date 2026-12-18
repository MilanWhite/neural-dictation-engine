# Stop only this checkout's dictation process. Its llama-server is in a job object and exits with it.
$ErrorActionPreference = 'Stop'
try {
    $scriptPath = Join-Path $PSScriptRoot 'dictation.py'
    $scriptArgument = '(?i)(?:^|\s)"?' + [regex]::Escape($scriptPath) + '"?(?=\s|$)'
    $targets = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^pythonw?\.exe$' -and $_.CommandLine -match $scriptArgument
    })
    foreach ($target in $targets) {
        # Recheck identity immediately before stopping, in case a process exited.
        $current = Get-CimInstance Win32_Process -Filter "ProcessId = $($target.ProcessId)"
        if ($current -and $current.CreationDate -eq $target.CreationDate) {
            try {
                Stop-Process -Id $target.ProcessId -Force -ErrorAction Stop
            } catch {
                # The process may have exited on its own between the check and the stop.
                $current = Get-CimInstance Win32_Process -Filter "ProcessId = $($target.ProcessId)"
                if ($current -and $current.CreationDate -eq $target.CreationDate) {
                    throw
                }
            }
        }
    }
    Write-Host 'Dictation stopped. Its microphone, local cleanup process and model memory are released.'
    exit 0
} catch {
    Write-Error "Could not stop dictation: $_" -ErrorAction Continue
    exit 1
}
