$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$target=Join-Path $root '.cpu-runtime/s4-installed-client'
$profile=Join-Path $root '.cpu-runtime/s69-upgrade-profile'
$installer=Join-Path $root '.cpu-runtime/s69-desktop-dist/ResearchClaw-0.7.1-dev.1-x64-Setup.exe'
if (!(Test-Path (Join-Path $target 'ResearchClaw.exe'))) {
    $existing=Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -like '*ResearchClaw*' }
    if ($existing) { throw 'Unknown existing installation; refusing to replace it' }
    $oldInstaller=Join-Path $root '.cpu-runtime/s4-desktop-dist/ResearchClaw-0.7.0-x64-Setup.exe'
    $p=Start-Process $oldInstaller -ArgumentList @('/S',"/D=$target") -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode -ne 0 -or !(Test-Path (Join-Path $target 'ResearchClaw.exe'))) { throw 'Original isolated installer failed' }
}
New-Item -ItemType Directory -Path (Join-Path $profile 'local-data/research') -Force | Out-Null
[IO.File]::WriteAllText((Join-Path $profile 'local-data/research/keep.json'),'{"fixture":"persistent research data","version":1}')
[IO.File]::WriteAllText((Join-Path $profile 'connection.json'),'{"schema":1,"origin":"http://127.0.0.1:18080"}')
$before=(Get-FileHash (Join-Path $profile 'local-data/research/keep.json')).Hash
$env:ELECTRON_RUN_AS_NODE=$null
$env:RESEARCHCLAW_DESKTOP_TEST_DATA=$profile
function RunSmoke {
    $p=Start-Process (Join-Path $target 'ResearchClaw.exe') -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw 'Packaged smoke failed' }
    $report=Get-Content (Join-Path $profile 'smoke-result.json') -Raw | ConvertFrom-Json
    if (!$report.passed -or !$report.packaged) { throw 'Packaged assertions failed' }
}
RunSmoke
$oldVersion=(Get-Content (Join-Path $profile 'smoke-result.json') -Raw | ConvertFrom-Json).version
if ($oldVersion -ne '0.7.0') { throw 'This scenario requires original v0.7.0; preserve existing unknown installation' }
$p=Start-Process $installer -ArgumentList @('/S',"/D=$target") -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) { throw 'Cross-version upgrade failed' }
RunSmoke
$newVersion=(Get-Content (Join-Path $profile 'smoke-result.json') -Raw | ConvertFrom-Json).version
if ($newVersion -notlike '0.7.1*') { throw 'New executable version mismatch' }
$uninstaller=Join-Path $target 'Uninstall ResearchClaw.exe'
$p=Start-Process $uninstaller -ArgumentList '/S' -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) { throw 'Uninstall failed' }
if ((Get-FileHash (Join-Path $profile 'local-data/research/keep.json')).Hash -ne $before) { throw 'Uninstall changed research data' }
$p=Start-Process $installer -ArgumentList @('/S',"/D=$target") -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) { throw 'Reinstall failed' }
RunSmoke
if ((Get-FileHash (Join-Path $profile 'local-data/research/keep.json')).Hash -ne $before) { throw 'Reinstall changed data' }
$result=@{passed=$true;old_version=$oldVersion;new_version=$newVersion;actual_upgrade=$true;actual_uninstall_reinstall=$true;fixture_data_hash_preserved=$before;installer_sha256=(Get-FileHash $installer).Hash;database_retention='requires separate native service restart acceptance';signed=(Get-AuthenticodeSignature $installer).Status.ToString()}
$json=$result | ConvertTo-Json
[IO.File]::WriteAllText((Join-Path $root '.cpu-runtime/s69-upgrade-result.json'),$json)
$json
