param([int]$Port=8011,[string]$DataDir='',[switch]$NoBrowser)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
if (-not $DataDir) { $DataDir=Join-Path $root 'local-data' }
$DataDir=[IO.Path]::GetFullPath($DataDir)
$python=Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Python environment missing. See RUNNING.md (v0.8).' }
if (-not (Test-Path -LiteralPath (Join-Path $root 'frontend/dist/index.html'))) { throw 'Build WebUI first: npm.cmd --prefix frontend run build' }
$url="http://127.0.0.1:$Port"
$ready=$false
try { $health=Invoke-RestMethod "$url/api/v1/health" -TimeoutSec 2; $ready=$health.service -eq 'backend' } catch {}
if (-not $ready) {
    & docker compose -f infra/compose.yaml up -d --wait
    if ($LASTEXITCODE -ne 0) { throw 'Local database services could not start. Start Docker Desktop, then retry.' }
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
    $arguments="-u -B `"$root\scripts\serve_local_web.py`" --port $Port --data-dir `"$DataDir`""
    $process=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $DataDir 'server.stdout.log') -RedirectStandardError (Join-Path $DataDir 'server.stderr.log')
    $deadline=[DateTime]::UtcNow.AddSeconds(90)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($process.HasExited) { throw "Web server exited. See $DataDir\server.stderr.log" }
        try { $health=Invoke-RestMethod "$url/api/v1/ready" -TimeoutSec 2; if ($health.status -eq 'ready') { $ready=$true; break } } catch {}
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { throw "Startup did not finish. See $DataDir\server.stderr.log" }
}
Write-Host "ResearchClaw: $url"
Write-Host "Local data: $DataDir"
if (-not $NoBrowser) { Start-Process $url -WindowStyle Hidden }
