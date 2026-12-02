param([switch]$Apply)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
foreach($ancestor in @($root,(Join-Path $root '.cpu-runtime'))){
 if((Get-Item -LiteralPath $ancestor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Linked cleanup ancestor forbidden'}
}
# Known reproducible pytest scratch only. No A14, ABC campaigns, user stores,
# active environments, datasets, model caches or Docker volumes are targets.
$names=@('abc-v08-full-regression','abc-v08-main-regression','abc-v08-regression',
 'abc-v08-main-regression','abc-v08-regression','tool-abc-full-tests','tool-abc-tests',
 'local-web-tests','local-web-final-tests','harness-v4-all-pytest',
 'loop-v3-final-regression','loop-v3-final-regression-r2','loop-v3-focused-r2','loop-v3-focused-r3',
 'packed-v7-all-pytest','query-revision-final-tests','query-revision-tools-tests',
 'research-acceptance-durable-regression','pytest-s45-full-20261130','pytest-s69-full',
 's3-authorized-regression','s3-full-tmp','s32-full-tmp','s22-full-r2-tmp','s22-full-tmp','s21-full-tmp')|Select-Object -Unique
$targets=@();$skipped=@()
foreach($name in $names){
 $path=[IO.Path]::GetFullPath((Join-Path $root ('.cpu-runtime/'+$name)))
 if(-not $path.StartsWith($root+'\.cpu-runtime\',[StringComparison]::OrdinalIgnoreCase)){throw 'Unsafe cleanup target'}
 if(-not(Test-Path -LiteralPath $path)){continue}
 $item=Get-Item -LiteralPath $path -Force
 if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){$skipped+=@{path=$name;reason='linked target'};continue}
 $pending=[Collections.Generic.Stack[string]]::new();$pending.Push($path)
 $files=[Collections.Generic.List[object]]::new();$links=@()
 while($pending.Count){
  $current=$pending.Pop()
  foreach($child in Get-ChildItem -LiteralPath ('\\?\'+$current) -Force){
   $plain=$child.FullName -replace '^\\\\\?\\',''
   if(-not $plain.StartsWith($path+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Unexpected physical path'}
   if($child.Attributes -band [IO.FileAttributes]::ReparsePoint){$links+=@{path=$plain;directory=[bool]$child.PSIsContainer};continue}
   if($child.PSIsContainer){$pending.Push($plain)}else{$files.Add($child)}
  }
 }
 $targets+=@{path=('.cpu-runtime/'+$name);bytes=($files|Measure-Object Length -Sum).Sum;files=$files.Count;detach_links=$links}
}
$report=@{version='0.8';apply=[bool]$Apply;targets=$targets;skipped=$skipped;bytes=(($targets|ForEach-Object{$_.bytes})|Measure-Object -Sum).Sum;recoverable='Regenerate by rerunning tests; historical scientific evidence was not removed'}
if($Apply){foreach($entry in $targets){
 foreach($link in $entry.detach_links){
  # Delete only the link node; never recurse into its destination.
  if($link.directory){[IO.Directory]::Delete(('\\?\'+$link.path),$false)}else{[IO.File]::Delete(('\\?\'+$link.path))}
 }
 Remove-Item -LiteralPath ('\\?\'+(Join-Path $root $entry.path)) -Recurse -Force
}}
$report|ConvertTo-Json -Depth 5|Set-Content -LiteralPath (Join-Path $root 'local-data/acceptance/v08-scratch-cleanup.json') -Encoding UTF8
Write-Output ($report|ConvertTo-Json -Depth 5)
