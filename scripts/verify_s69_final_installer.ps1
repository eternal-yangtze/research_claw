param([string]$Version='0.7.1-dev.1',[string]$ReportName='s69-final-installer-result.json')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$target=Join-Path $root '.cpu-runtime/s4-installed-client'
$profile=Join-Path $root '.cpu-runtime/s69-upgrade-profile'
$installer=Join-Path $root ('.cpu-runtime/s69-desktop-dist/ResearchClaw-'+$Version+'-x64-Setup.exe')
$fixture=Join-Path $profile 'local-data/research/keep.json'
if (!(Test-Path $fixture) -or !(Test-Path (Join-Path $target 'ResearchClaw.exe'))) {throw 'Requires previously verified isolated installation; no unknown target is modified'}
$before=(Get-FileHash $fixture).Hash
$native=Join-Path $root '.cpu-runtime/local-install-acceptance'
$account=Get-Content (Join-Path $native 'retention-fixture.json') -Raw | ConvertFrom-Json
$body=@{user_id=$account.user_id;password=$account.password} | ConvertTo-Json
$null=Invoke-RestMethod 'http://127.0.0.1:18080/api/v1/auth/login' -Method Post -ContentType 'application/json' -Body $body -SessionVariable login
$planUri='http://127.0.0.1:18080/api/v1/research-plans/'+$account.plan.id
$planBefore=Invoke-RestMethod $planUri -WebSession $login | ConvertTo-Json -Depth 100 -Compress
$p=Start-Process (Join-Path $target 'Uninstall ResearchClaw.exe') -ArgumentList '/S' -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) {throw 'Uninstall failed'}
if ((Get-FileHash $fixture).Hash -ne $before) {throw 'Persistent research fixture changed after uninstall'}
$p=Start-Process $installer -ArgumentList @('/S',"/D=$target") -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -ne 0) {throw 'Final reinstall failed'}
$env:ELECTRON_RUN_AS_NODE=$null
$env:RESEARCHCLAW_DESKTOP_TEST_DATA=$profile
$p=Start-Process (Join-Path $target 'ResearchClaw.exe') -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru
$smoke=Get-Content (Join-Path $profile 'smoke-result.json') -Raw | ConvertFrom-Json
if ($p.ExitCode -ne 0 -or !$smoke.passed -or !$smoke.packaged -or $smoke.version -ne $Version) {throw 'Final installed smoke failed'}
$null=Invoke-RestMethod 'http://127.0.0.1:18080/api/v1/auth/login' -Method Post -ContentType 'application/json' -Body $body -SessionVariable afterLogin
$planAfter=Invoke-RestMethod $planUri -WebSession $afterLogin | ConvertTo-Json -Depth 100 -Compress
if ($planBefore -ne $planAfter -or (Get-FileHash $fixture).Hash -ne $before) {throw 'Uninstall/reinstall changed persisted data'}
$report=@{passed=$true;actual_uninstall_reinstall=$true;packaged_smoke=$true;version=$smoke.version;research_file_preserved=$true;native_login_preserved=$true;native_plan_unchanged=$true;installer_sha256=(Get-FileHash $installer).Hash;installer_bytes=(Get-Item $installer).Length;signature=(Get-AuthenticodeSignature $installer).Status.ToString();model_calls=0;scope='Isolated Windows x64 installation; historical database import not implied'}
$json=$report | ConvertTo-Json
if ($ReportName -notmatch '^[a-zA-Z0-9_.-]+\.json$') {throw 'Invalid report filename'}
[IO.File]::WriteAllText((Join-Path $root ('.cpu-runtime/'+$ReportName)),$json)
$json
