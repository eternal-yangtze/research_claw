$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root 'deploy/.env.public.local'
$composeFile = Join-Path $root 'deploy/compose.public-local.dependencies.yaml'
$runtime = Join-Path $root 'public_runtime'
$dockerConfig = Join-Path $root 'deploy/.docker-public-local'
if (-not (Test-Path $envFile)) { throw 'Missing deploy/.env.public.local.' }
New-Item -ItemType Directory -Force -Path $dockerConfig | Out-Null
$dockerConfigFile = Join-Path $dockerConfig 'config.json'
if (-not (Test-Path $dockerConfigFile)) { [IO.File]::WriteAllText($dockerConfigFile, '{}') }
$env:DOCKER_CONFIG = $dockerConfig
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path $root "self-revisev0.6/backups/public-local-$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
Set-Location $root

& docker compose --env-file $envFile -f $composeFile exec -T postgres pg_dump -U researchclaw -d researchclaw -Fc -f /tmp/researchclaw.dump
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL backup failed.' }
$postgresId = (& docker compose --env-file $envFile -f $composeFile ps -q postgres).Trim()
if (-not $postgresId) { throw 'Public-local PostgreSQL container is not running.' }
& docker cp "${postgresId}:/tmp/researchclaw.dump" (Join-Path $backup 'postgres.dump')
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL dump copy failed.' }

# Copying live Qdrant storage races segment compaction. Collection snapshots are
# consistent and can be restored independently without stopping the service.
$snapshotDir = Join-Path $backup 'qdrant_snapshots'
New-Item -ItemType Directory -Force -Path $snapshotDir | Out-Null
$collections = (Invoke-RestMethod -Method Get -Uri 'http://127.0.0.1:56333/collections').result.collections
foreach ($collection in $collections) {
    $name = [Uri]::EscapeDataString([string]$collection.name)
    $created = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:56333/collections/$name/snapshots?wait=true"
    if (-not $created.result.name) { throw "Qdrant snapshot failed for $($collection.name)." }
    $snapshot = [Uri]::EscapeDataString([string]$created.result.name)
    $destination = Join-Path $snapshotDir "$($collection.name)--$($created.result.name)"
    Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:56333/collections/$name/snapshots/$snapshot" -OutFile $destination
}
if (Test-Path (Join-Path $runtime 'web_workspace')) {
    Copy-Item -Recurse -Force (Join-Path $runtime 'web_workspace') (Join-Path $backup 'web_state')
}
Get-ChildItem -File -Recurse $backup | Get-FileHash -Algorithm SHA256 |
    Select-Object Path, Hash | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $backup 'sha256.json')
Write-Host "Backup created at $backup"
