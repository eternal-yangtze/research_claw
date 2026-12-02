param([switch]$Apply)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
# Explicitly reviewed reproducible fixtures only. Never target scientific campaigns,
# old version evidence, active environments, backup databases or model stores.
$names=@('.test_tmp',
 '.cpu-runtime/s1-clean','.cpu-runtime/s11-fixes-r1',
 '.cpu-runtime/s11-full-r1','.cpu-runtime/s11-full-r2','.cpu-runtime/s11-full-r3',
 '.cpu-runtime/s3-resume-full',
 '.cpu-runtime/pytest-dev3-16f328f36cf845beb7706c8ec2eaa969',
 '.cpu-runtime/v08-delivery-regression','.cpu-runtime/v08-final-focused',
 '.cpu-runtime/v08-final-verification')
$report=@{version='0.8';apply=[bool]$Apply;removed=@();skipped=@();bytes=0L;detached_links=0}
foreach($relative in $names){
 $target=[IO.Path]::GetFullPath((Join-Path $root $relative))
 if(-not $target.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Unsafe target'}
 if(-not(Test-Path -LiteralPath $target)){continue}
 try{
  $ancestor=Get-Item -LiteralPath $target -Force
  while($ancestor.FullName -ne $root){
   if($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Linked ancestor forbidden'}
   $ancestor=$ancestor.Parent
  }
  $pending=[Collections.Generic.Stack[string]]::new();$pending.Push($target)
  $links=@();$bytes=0L
  while($pending.Count){
   foreach($entry in Get-ChildItem -LiteralPath ('\\?\'+$pending.Pop()) -Force -ErrorAction Stop){
    $plain=$entry.FullName -replace '^\\\\\?\\',''
    if(-not $plain.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Traversal escaped target'}
    if($entry.Attributes -band [IO.FileAttributes]::ReparsePoint){$links+=@{path=$plain;directory=[bool]$entry.PSIsContainer};continue}
    if($entry.PSIsContainer){$pending.Push($plain)}else{$bytes+=$entry.Length}
   }
  }
  if($Apply){
   foreach($link in $links){
    if($link.directory){[IO.Directory]::Delete(('\\?\'+$link.path),$false)}else{[IO.File]::Delete(('\\?\'+$link.path))}
   }
   Remove-Item -LiteralPath ('\\?\'+$target) -Recurse -Force
  }
  $report.removed+=@{path=$relative;bytes=$bytes;links=$links.Count}
  $report.bytes+=$bytes;$report.detached_links+=$links.Count
 }catch{$report.skipped+=@{path=$relative;reason=$_.Exception.Message}}
}
# Delete a downloaded archive only after EVERY entry matches the extracted runtime.
$archivePath=Join-Path $root 'cache/llama-b12602-bin-win-cpu-x64.zip'
if(Test-Path -LiteralPath $archivePath){
 try{
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive=[IO.Compression.ZipFile]::OpenRead($archivePath)
  try{
   $entries=0
   foreach($entry in $archive.Entries){
    if(-not $entry.Name){continue}
    $runtimeRoot=[IO.Path]::GetFullPath((Join-Path $root 'cache/llama-b12602'))
    $extracted=[IO.Path]::GetFullPath((Join-Path $runtimeRoot $entry.FullName))
    if(-not $extracted.StartsWith($runtimeRoot+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Unsafe ZIP entry'}
    $stream=$entry.Open();$hash=[Security.Cryptography.SHA256]::Create()
    try{$expected=[BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-','')}finally{$stream.Dispose();$hash.Dispose()}
    if((Get-FileHash -LiteralPath $extracted -Algorithm SHA256).Hash -ne $expected){throw 'Extracted runtime mismatch; keep ZIP'}
    $entries++
   }
   if(-not $entries){throw 'Empty ZIP'}
  }finally{$archive.Dispose()}
  $bytes=(Get-Item -LiteralPath $archivePath).Length
  if($Apply){Remove-Item -LiteralPath $archivePath -Force}
  $report.removed+=@{path='cache/llama-b12602-bin-win-cpu-x64.zip';bytes=$bytes;verified_entries=$entries}
  $report.bytes+=$bytes
 }catch{$report.skipped+=@{path='cache/llama-b12602-bin-win-cpu-x64.zip';reason=$_.Exception.Message}}
}
# Only genuinely empty directories; preserve all nonempty backup/history content.
foreach($relative in @('backups/public-local-20261122-153140','self-revisev0')){
 $path=[IO.Path]::GetFullPath((Join-Path $root $relative))
 if(-not $path.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Unsafe empty target'}
 if(Test-Path -LiteralPath $path){try{
  if((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){continue}
  if(@(Get-ChildItem -LiteralPath $path -Force).Count -eq 0){
   if($Apply){[IO.Directory]::Delete($path,$false)}
   $report.removed+=@{path=$relative;bytes=0;empty=$true}
  }
 }catch{$report.skipped+=@{path=$relative;reason=$_.Exception.Message}}}
}
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $root 'local-data/acceptance/v08-directory-cleanup.json') -Encoding UTF8
$report | ConvertTo-Json -Depth 6
