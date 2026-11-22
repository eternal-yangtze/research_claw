$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root 'public_runtime'
foreach ($name in @('frontend','backend')) {
    $pidFile = Join-Path $runtime "$name.pid"
    if (Test-Path $pidFile) {
        $trackedPid = [int](Get-Content $pidFile)
        Stop-Process -Id $trackedPid -ErrorAction SilentlyContinue
        Remove-Item $pidFile -Force
    }
}
$envFile = Join-Path $root 'deploy/.env.public.local'
$composeFile = Join-Path $root 'deploy/compose.public-local.dependencies.yaml'
$dockerConfig = Join-Path $root 'deploy/.docker-public-local'
$env:DOCKER_CONFIG = $dockerConfig
Set-Location $root
& docker compose --env-file $envFile -f $composeFile stop
if ($LASTEXITCODE -ne 0) { throw 'Failed to stop isolated persistence services.' }
Write-Host 'Stopped public-local processes and containers. Data volumes were preserved.'
