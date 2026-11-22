$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root 'public_runtime'
$binary = Join-Path $root 'tools/cloudflared.exe'
$pidFile = Join-Path $runtime 'cloudflared.pid'
$stdout = Join-Path $runtime 'cloudflared.stdout.log'
$stderr = Join-Path $runtime 'cloudflared.stderr.log'
$urlFile = Join-Path $runtime 'quick-tunnel-url.txt'

if (-not (Test-Path $binary)) { throw 'Missing tools/cloudflared.exe.' }
try {
    $ready = Invoke-RestMethod -Uri 'http://127.0.0.1:18000/api/v1/ready' -TimeoutSec 10
    if ($ready.status -ne 'ready') { throw 'Backend is not ready.' }
} catch { throw 'ResearchClaw public-local is not ready. Start it before opening a tunnel.' }

if (Test-Path $pidFile) {
    $oldPid = [int](Get-Content $pidFile)
    if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) {
        if (Test-Path $urlFile) { Write-Host "Quick Tunnel is already running at $(Get-Content $urlFile)"; exit 0 }
        throw 'cloudflared is already running but its URL has not been recorded; inspect public_runtime logs.'
    }
}

New-Item -ItemType Directory -Force -Path $runtime | Out-Null
Remove-Item $stdout,$stderr,$urlFile -Force -ErrorAction SilentlyContinue
$process = Start-Process $binary -ArgumentList @('tunnel','--url','http://127.0.0.1:8080','--no-autoupdate') `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
[IO.File]::WriteAllText($pidFile, [string]$process.Id)

$deadline = (Get-Date).AddSeconds(60)
$url = $null
while ((Get-Date) -lt $deadline -and -not $process.HasExited) {
    Start-Sleep -Milliseconds 500
    $text = ((Get-Content $stdout -Raw -ErrorAction SilentlyContinue) + "`n" +
             (Get-Content $stderr -Raw -ErrorAction SilentlyContinue))
    $match = [regex]::Match($text, 'https://[a-z0-9-]+\.trycloudflare\.com')
    if ($match.Success) { $url = $match.Value; break }
}
if (-not $url) {
    if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    throw "Quick Tunnel did not produce a URL. Inspect $stderr"
}
[IO.File]::WriteAllText($urlFile, $url)
Write-Host "Quick Tunnel is ready at $url"
Write-Host "PID $($process.Id); stop it with scripts/stop_quick_tunnel.ps1"

