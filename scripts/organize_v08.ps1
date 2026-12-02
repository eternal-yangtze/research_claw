param([switch]$Apply)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$moves=[ordered]@{
 '.env.web'='config/runtime/.env.web'
 '.gpu.env'='config/gpu/.env.legacy'
 '.env.gpu.local'='config/gpu/.env.current.local'
 '.env.gpu.next.local'='config/gpu/.env.next.local'
 '.env.gpu.previous.local'='config/gpu/.env.previous.local'
 '.env.gpu.known_hosts'='config/gpu/known_hosts'
 '.env.gpu.example'='config/gpu/.env.example'
 '.env.cpu.example'='config/cpu.env.example'
 'LOCAL_WEB_GUIDE.md'='docs/private/archive/v07-local-web/LOCAL_WEB_GUIDE.md'
 'LOCAL_WEB_ACCEPTANCE.md'='docs/private/archive/v07-local-web/LOCAL_WEB_ACCEPTANCE.md'
 'PRODUCTIZATION_PLAN.md'='docs/private/archive/v07-local-web/PRODUCTIZATION_PLAN.md'
 'EXPERIMENTS_INDEX.md'='docs/private/archive/v07-local-web/EXPERIMENTS_INDEX.md'
 'CLEANUP_SUMMARY.md'='docs/private/archive/v07-local-web/CLEANUP_SUMMARY.md'
 'README_myself.md'='docs/private/archive/v07-local-web/README_myself.md'
 'deploy/README.md'='docs/private/archive/v07-deploy/README.md'
 'deploy/STORAGE-MIGRATION.md'='docs/private/archive/v07-deploy/STORAGE-MIGRATION.md'
}
$changes=@()
foreach($pair in $moves.GetEnumerator()){
 $source=[IO.Path]::GetFullPath((Join-Path $root $pair.Key));$target=[IO.Path]::GetFullPath((Join-Path $root $pair.Value))
 if(-not $source.StartsWith($root+'\') -or -not $target.StartsWith($root+'\')){throw 'Invalid move target'}
 if(-not (Test-Path -LiteralPath $source)){continue}
 if(Test-Path -LiteralPath $target){throw "Existing destination: $($pair.Value)"}
 $sha=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
 if($Apply){New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target)|Out-Null;Move-Item -LiteralPath $source -Destination $target
 if((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha){throw 'Moved file digest differs'}}
 $changes+=@{source=$pair.Key;target=$pair.Value;sha256=$sha}
}
# Bulk mechanical reference rewrite only, never edit raw experiment evidence.
$replacements=[ordered]@{
 '.env.gpu.previous.local'='config/gpu/.env.previous.local'
 '.env.gpu.next.local'='config/gpu/.env.next.local'
 '.env.gpu.local'='config/gpu/.env.current.local'
 '.env.gpu.known_hosts'='config/gpu/known_hosts'
 '.env.gpu.example'='config/gpu/.env.example'
 '.env.cpu.example'='config/cpu.env.example'
}
if($Apply){
 $files=@(Get-ChildItem -LiteralPath (Join-Path $root 'scripts') -File -Filter '*.py')+@(Get-ChildItem -LiteralPath (Join-Path $root 'scripts') -File -Filter '*.cjs')
 $files+=Get-Item -LiteralPath (Join-Path $root 'src/researchclaw/knowledge/gpu_client.py')
 $utf8=[Text.UTF8Encoding]::new($false)
 foreach($file in $files){
  $before=[IO.File]::ReadAllText($file.FullName);$after=$before
  foreach($pair in $replacements.GetEnumerator()){$after=$after.Replace($pair.Key,$pair.Value)}
  # Old one-off probes share the relocated Web secret; active launchers use load_project_env.
  if($file.Name -notin @('organize_v08.ps1','serve_local_web.py')){$after=$after.Replace("ROOT / `".env.web`"","ROOT / `"config/runtime/.env.web`"").Replace("ROOT / '.env.web'","ROOT / 'config/runtime/.env.web'").Replace("ROOT/'.env.web'","ROOT/'config/runtime/.env.web'").Replace("root, '.env.web'","root, 'config/runtime/.env.web'")}
  if($after -cne $before){[IO.File]::WriteAllText($file.FullName,$after,$utf8)}
 }
 $out=Join-Path $root 'local-data/acceptance/v08-file-organization.json'
 function Expand-MoveEntries($value){
  if($value -is [array]){foreach($entry in $value){Expand-MoveEntries $entry}}
  elseif($value.PSObject.Properties['target']){Write-Output $value}
  elseif($value.PSObject.Properties['value']){Expand-MoveEntries $value.value}
  else{throw 'Invalid previous organization receipt'}
 }
 $previous=@();if(Test-Path -LiteralPath $out){$previous=@(Expand-MoveEntries (Get-Content -LiteralPath $out -Raw|ConvertFrom-Json))}
 ConvertTo-Json -InputObject @($previous+$changes) -Depth 5 | Set-Content -LiteralPath $out -Encoding UTF8
}
$changes|ForEach-Object{Write-Output ($_.source+' -> '+$_.target)}
