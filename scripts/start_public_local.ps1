$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root 'deploy/.env.public.local'
$composeFile = Join-Path $root 'deploy/compose.public-local.dependencies.yaml'
$runtime = Join-Path $root 'public_runtime'
$dockerConfig = Join-Path $root 'deploy/.docker-public-local'
if (-not (Test-Path $envFile)) { throw 'Missing deploy/.env.public.local. Run scripts/initialize_public_local.ps1 first.' }
if (-not (Test-Path (Join-Path $root '.venv/Scripts/python.exe'))) { throw 'Missing project .venv.' }
if (-not (Test-Path (Join-Path $root 'frontend/node_modules'))) { throw 'Missing frontend/node_modules; run npm install in frontend first.' }
New-Item -ItemType Directory -Force -Path $runtime,$dockerConfig | Out-Null
$dockerConfigFile = Join-Path $dockerConfig 'config.json'
if (-not (Test-Path $dockerConfigFile)) { [IO.File]::WriteAllText($dockerConfigFile, '{}') }
$env:DOCKER_CONFIG = $dockerConfig

function Import-DotEnv([string]$Path) {
    Get-Content $Path | ForEach-Object {
        if ($_ -match '^([^#=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2], 'Process') }
    }
}
Import-DotEnv (Join-Path $root '.env')
Import-DotEnv $envFile
$env:RESEARCHCLAW_POSTGRES_DSN = "postgresql://researchclaw:$($env:POSTGRES_PASSWORD)@127.0.0.1:55432/researchclaw"
$env:RESEARCHCLAW_QDRANT_URL = 'http://127.0.0.1:56333'
$env:RESEARCHCLAW_REDIS_URL = 'redis://127.0.0.1:56379/0'
$env:RESEARCHCLAW_WEB_WORKSPACE = (Join-Path $runtime 'web_workspace')
$env:RESEARCHCLAW_SECURE_COOKIE = '1'
$env:RESEARCHCLAW_KNOWLEDGE_BACKEND = 'qdrant'
$env:RESEARCHCLAW_VECTOR_BACKEND = 'qdrant'
$env:RESEARCHCLAW_RETRIEVAL_BACKEND = 'neural'
$env:RESEARCHCLAW_NEURAL_BACKEND = 'local_cpu'
$env:RESEARCHCLAW_CPU_LOCAL_ONLY = 'false'
$env:RESEARCHCLAW_FRONTEND_ORIGINS = 'http://127.0.0.1:8080,http://localhost:8080'
$env:RESEARCHCLAW_API_TARGET = 'http://127.0.0.1:18000'
Set-Location $root

& docker info *> $null
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop is not running.' }
& docker compose --env-file $envFile -f $composeFile up -d --pull never --wait --wait-timeout 120
if ($LASTEXITCODE -ne 0) { throw 'Failed to start isolated persistence services.' }

function Start-TrackedProcess([string]$Name, [string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory) {
    $pidFile = Join-Path $runtime "$Name.pid"
    if (Test-Path $pidFile) {
        $oldPid = [int](Get-Content $pidFile)
        if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) { return }
    }
    $process = Start-Process $FilePath -ArgumentList $Arguments -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $runtime "$Name.stdout.log") `
        -RedirectStandardError (Join-Path $runtime "$Name.stderr.log")
    [IO.File]::WriteAllText($pidFile, [string]$process.Id)
}

Start-TrackedProcess 'backend' (Join-Path $root '.venv/Scripts/python.exe') @('-B','scripts/serve_backend.py','--host','127.0.0.1','--port','18000') $root
Start-TrackedProcess 'frontend' 'npm.cmd' @('--prefix','frontend','run','dev','--','--host','127.0.0.1','--port','8080','--strictPort') $root
& (Join-Path $root '.venv/Scripts/python.exe') scripts/verify_public_local.py --wait 300 --mode hybrid
if ($LASTEXITCODE -ne 0) { throw 'The public-local stack did not pass readiness checks.' }
Write-Host 'ResearchClaw public-local is ready at http://127.0.0.1:8080'
Write-Host 'No public tunnel has been opened yet.'
