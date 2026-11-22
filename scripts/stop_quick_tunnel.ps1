$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root 'public_runtime'
$pidFile = Join-Path $runtime 'cloudflared.pid'
if (Test-Path $pidFile) {
    $tunnelPid = [int](Get-Content $pidFile)
    $process = Get-Process -Id $tunnelPid -ErrorAction SilentlyContinue
    if ($process) { Stop-Process -Id $tunnelPid }
    Remove-Item $pidFile -Force
}
Write-Host 'Quick Tunnel stopped. The previous temporary URL is no longer public.'
