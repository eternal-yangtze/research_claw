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
$lastPublicError = $null
$publicReady = $false
$process = $null
$url = $null

for ($attempt = 1; $attempt -le 3 -and -not $publicReady; $attempt++) {
    Remove-Item $stdout,$stderr,$pidFile,$urlFile -Force -ErrorAction SilentlyContinue
    Write-Host "Opening Quick Tunnel (attempt $attempt of 3)..."
    $process = Start-Process $binary -ArgumentList @('tunnel','--url','http://127.0.0.1:8080','--protocol','http2','--no-autoupdate') `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    [IO.File]::WriteAllText($pidFile, [string]$process.Id)

    $urlDeadline = (Get-Date).AddSeconds(30)
    $url = $null
    while ((Get-Date) -lt $urlDeadline -and -not $process.HasExited) {
        Start-Sleep -Milliseconds 500
        $text = ((Get-Content $stdout -Raw -ErrorAction SilentlyContinue) + "`n" +
                 (Get-Content $stderr -Raw -ErrorAction SilentlyContinue))
        $match = [regex]::Match($text, 'https://[a-z0-9-]+\.trycloudflare\.com')
        if ($match.Success) { $url = $match.Value; break }
    }

    if ($url) {
        [IO.File]::WriteAllText($urlFile, $url)
        $publicDeadline = (Get-Date).AddSeconds(120)
        $tunnelHost = ([uri]$url).Host
        while ((Get-Date) -lt $publicDeadline -and -not $process.HasExited) {
            try {
                # Quick Tunnel DNS can appear on public resolvers after the
                # local resolver has cached NXDOMAIN. Resolve publicly and pin
                # that edge IP while preserving the TLS hostname.
                $edgeIp = Resolve-DnsName -Name $tunnelHost -Server '8.8.8.8' -Type A -ErrorAction Stop |
                    Where-Object IPAddress | Select-Object -First 1 -ExpandProperty IPAddress
                if (-not $edgeIp) { throw 'Quick Tunnel hostname has no public IPv4 address yet' }
                $resolve = "${tunnelHost}:443:${edgeIp}"
                $pageStatus = & curl.exe --silent --location --max-time 8 --resolve $resolve --output NUL --write-out '%{http_code}' $url
                if ($LASTEXITCODE -ne 0) { throw "curl page check failed with exit code $LASTEXITCODE" }
                $healthText = & curl.exe --silent --location --max-time 8 --resolve $resolve "$url/api/v1/ready"
                if ($LASTEXITCODE -ne 0) { throw "curl ready check failed with exit code $LASTEXITCODE" }
                $health = $healthText | ConvertFrom-Json
                if ($pageStatus -eq '200' -and $health.status -eq 'ready') {
                    $publicReady = $true
                    break
                }
                $lastPublicError = "Unexpected public response: HTTP $pageStatus, status $($health.status)"
            } catch {
                $lastPublicError = $_.Exception.Message
            }
            Start-Sleep -Seconds 2
        }
    } else {
        $lastPublicError = 'cloudflared did not produce a URL'
    }

    if ($publicReady) { break }
    if ($process.HasExited) {
        $lastLogLine = Get-Content $stderr -Tail 1 -ErrorAction SilentlyContinue
        $lastPublicError = "cloudflared exited before the public route became ready: $lastLogLine"
    } else {
        Stop-Process -Id $process.Id -Force
    }
    Remove-Item $pidFile,$urlFile -Force -ErrorAction SilentlyContinue
    Write-Warning "Quick Tunnel attempt $attempt failed: $lastPublicError"
}

if (-not $publicReady) {
    throw "Quick Tunnel did not become publicly ready after 3 attempts: $lastPublicError. Inspect $stderr"
}
Write-Host "Quick Tunnel is ready at $url"
Write-Host 'Public page HTTP 200; /api/v1/ready returned ready.'
Write-Host "PID $($process.Id); stop it with scripts/stop_quick_tunnel.ps1"
