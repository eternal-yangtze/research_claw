param(
    [string]$AdminUserId,
    [ValidateRange(1024, 65535)][int]$Port = 8080,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$target = Join-Path $root 'deploy/.env.public.local'
if ((Test-Path $target) -and -not $Force) {
    throw 'deploy/.env.public.local already exists. Use -Force only when intentionally rotating the public-local instance secrets.'
}
if (-not $AdminUserId) { $AdminUserId = Read-Host 'Administrator user ID' }
if ($AdminUserId -notmatch '^(?!\.{1,2}$)[a-zA-Z0-9_@.-]{1,64}$') {
    throw 'Administrator user ID must contain only letters, digits, _, @, ., or - (1-64 characters).'
}
$secureInvite = Read-Host 'Registration invite code (16+ characters; input is hidden)' -AsSecureString
$invitePointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureInvite)
try {
    $InviteCode = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($invitePointer)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($invitePointer)
}
if ($InviteCode.Length -lt 16 -or $InviteCode.Length -gt 256 -or $InviteCode -match '[\r\n#=]') {
    throw 'Invite code must be 16-256 characters and cannot contain a newline, #, or =.'
}

function New-HexSecret {
    $bytes = New-Object byte[] 32
    $generator = [Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $generator.GetBytes($bytes)
    } finally {
        $generator.Dispose()
    }
    return ([BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
}

$content = @"
RESEARCHCLAW_IMAGE_TAG=v0.6-public-local
RESEARCHCLAW_PUBLIC_ENV_FILE=.env.public.local
RESEARCHCLAW_PUBLIC_PORT=$Port
POSTGRES_PASSWORD=$(New-HexSecret)
RESEARCHCLAW_WEB_PASSWORD=$InviteCode
RESEARCHCLAW_JWT_SECRET=$(New-HexSecret)
RESEARCHCLAW_ADMIN_USER_ID=$AdminUserId
RESEARCHCLAW_ALLOW_LEGACY_LOGIN=0
RESEARCHCLAW_INFERENCE_PROFILE=api_enhanced
RESEARCHCLAW_WEB_MODEL_STREAM=1
RESEARCHCLAW_WEB_MODEL_TIMEOUT_SECONDS=240
RESEARCHCLAW_WEB_AGENT_TIMEOUT_SECONDS=600
RESEARCHCLAW_CONTEXT_WINDOW=16384
RESEARCHCLAW_CONTEXT_ENCODING=cl100k_base
RESEARCHCLAW_CONTEXT_ENCODING_VERIFIED=0
RESEARCHCLAW_CPU_THREADS=4
RESEARCHCLAW_WORKERS=2
RESEARCHCLAW_QUEUE_CAPACITY=32
RESEARCHCLAW_OWNER_CAPACITY=4
RESEARCHCLAW_ADMIN_ALERT_CONCURRENCY=2
RESEARCHCLAW_ALLOW_DIRECT_INGEST=0
"@
[IO.File]::WriteAllText($target, $content, [Text.UTF8Encoding]::new($false))
Write-Host 'Created deploy/.env.public.local with locally generated secrets.'
Write-Host 'The public-local database and files are independent from the development environment.'
