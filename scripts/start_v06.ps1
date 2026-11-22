$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$expectedVenv = [IO.Path]::GetFullPath((Join-Path $root '.venv'))
if (-not $env:VIRTUAL_ENV -or [IO.Path]::GetFullPath($env:VIRTUAL_ENV) -ne $expectedVenv) {
    throw 'Activate .venv before running scripts/start_v06.cmd.'
}

Set-Location $root
docker compose -f infra/compose.yaml up -d
if ($LASTEXITCODE -ne 0) { throw 'Failed to start PostgreSQL/Qdrant from infra/compose.yaml.' }
docker compose -f infra/compose.harness.yaml up -d redis
if ($LASTEXITCODE -ne 0) { throw 'Failed to start Redis from infra/compose.harness.yaml.' }

$env:RESEARCHCLAW_INFERENCE_PROFILE = 'api_enhanced'
$env:RESEARCHCLAW_NEURAL_BACKEND = 'local_cpu'
$artifact = Join-Path $root 'self-revisev0.6/artifacts/p6c-release-r1'
New-Item -ItemType Directory -Force -Path $artifact | Out-Null

if (-not (Get-NetTCPConnection -LocalPort 8011 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process python -ArgumentList '-B','scripts/serve_backend.py','--port','8011' `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $artifact 'backend.stdout.log') `
        -RedirectStandardError (Join-Path $artifact 'backend.stderr.log')
}

$env:RESEARCHCLAW_API_TARGET = 'http://127.0.0.1:8011'
if (-not (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process npm.cmd -ArgumentList '--prefix','frontend','run','dev' `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $artifact 'frontend.stdout.log') `
        -RedirectStandardError (Join-Path $artifact 'frontend.stderr.log')
}

Write-Host 'ResearchClaw v0.6 is starting:'
Write-Host '  Web:    http://127.0.0.1:5173'
Write-Host '  Health: http://127.0.0.1:8011/api/v1/health'
