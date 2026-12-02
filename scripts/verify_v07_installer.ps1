$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$target = Join-Path $root '.cpu-runtime\s4-installed-client'
$installer = Join-Path $root '.cpu-runtime\s4-desktop-dist\ResearchClaw-0.7.0-x64-Setup.exe'
$existing = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -like '*ResearchClaw*' }
if ($existing | Where-Object { $_.InstallLocation -and $_.InstallLocation.TrimEnd('\') -ne $target }) { throw 'Existing different ResearchClaw installation; refusing to overwrite' }
$env:ELECTRON_RUN_AS_NODE = $null
$profile = Join-Path $root '.cpu-runtime\s4-installed-profile'
New-Item -ItemType Directory -Path $profile -Force | Out-Null
$env:RESEARCHCLAW_DESKTOP_TEST_DATA = $profile
function Smoke {
    $p = Start-Process (Join-Path $target 'ResearchClaw.exe') -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw 'Installed application smoke failed' }
    if (!(Test-Path (Join-Path $profile 'smoke-result.json'))) { throw 'Missing smoke evidence' }
    if (!((Get-Content (Join-Path $profile 'smoke-result.json') -Raw | ConvertFrom-Json).passed)) { throw 'Smoke assertions failed' }
}
$p = Start-Process $installer -ArgumentList @('/S', "/D=$target") -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) { throw 'Installer failed' }
Smoke
$p = Start-Process $installer -ArgumentList @('/S', "/D=$target") -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) { throw 'Reinstall failed' }
Smoke
@{status='passed'; installer_sha256=(Get-FileHash $installer).Hash; installed_executable=(Join-Path $target 'ResearchClaw.exe'); isolated_profile=$profile; fresh_install=$true; same_version_reinstall=$true; actual_cross_version_upgrade='not_run'; signed=(Get-AuthenticodeSignature $installer).Status.ToString()} | ConvertTo-Json
