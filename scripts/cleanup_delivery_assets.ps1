param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$reportRoot = Join-Path $root 'self-revisev0.8/delivery'
New-Item -ItemType Directory -Force -Path $reportRoot | Out-Null
$script:unreadable = [Collections.Generic.List[string]]::new()
function Get-PhysicalFiles([string]$path) {
    $pending = [Collections.Generic.Stack[string]]::new()
    $pending.Push($path)
    while ($pending.Count) {
        $current = $pending.Pop()
        try { $items = @(Get-ChildItem -LiteralPath $current -Force -ErrorAction Stop) }
        catch { $script:unreadable.Add($current); continue }
        foreach ($item in $items) {
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
            if ($item.PSIsContainer) { $pending.Push($item.FullName) }
            else { $item }
        }
    }
}
function Get-Snapshot([string[]]$paths) {
    $rows = foreach ($relative in $paths) {
        $path = Join-Path $root $relative
        if (-not (Test-Path -LiteralPath $path)) { continue }
        foreach ($file in Get-PhysicalFiles $path) {
            [pscustomobject]@{path=$file.FullName.Substring($root.Length+1); bytes=$file.Length;
                sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
        }
    }
    @($rows | Sort-Object path -Unique)
}
# Entire A14 campaigns and both ABC generations are protected, not just winning results.
$protected = @('self-revisev0.7','self-revisev0.8/results','self-revisev0.8/tool-abc-results',
    '.cpu-runtime/abc-v08','.cpu-runtime/tool-abc-v08','.cpu-runtime/research-history','.cpu-runtime/users')
$protected += @(Get-ChildItem -LiteralPath (Join-Path $root '.cpu-runtime') -Directory |
    Where-Object { $_.Name -match 'a14' } | ForEach-Object { '.cpu-runtime/'+$_.Name })
# Fixed, reviewed targets only. Preserve installed-test data and all live environments.
$targets = @(
    '.cpu-runtime/retired-productization-v4/.cpu-runtime',
    '.cpu-runtime/retired-productization-v4/desktop/node_modules',
    '.cpu-runtime/packaged-bootstrap-KAqYWv',
    '.cpu-runtime/packaged-bootstrap-rMpSwX',
    '.cpu-runtime/packaged-bootstrap-S6f3K7',
    '.cpu-runtime/packaged-bootstrap-tJzC35',
    '.cpu-runtime/packaged-bootstrap-vhvSud',
    '.cpu-runtime/local-install-acceptance/engine/python',
    '.cpu-runtime/local-install-acceptance/engine/assets',
    'self-revise/backend-revise/internal_experiments/assets/datasets/workspace_batch_vit_v2',
    '__pycache__'
)
$beforeFiles = @(Get-PhysicalFiles $root)
$beforeBytes = ($beforeFiles | Measure-Object Length -Sum).Sum
$unreadableBefore = @($script:unreadable | Sort-Object -Unique)
$before = @(Get-Snapshot $protected)
$before | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $reportRoot 'protected-before.json') -Encoding UTF8
$inventory = foreach ($relative in $targets) {
    $path = [IO.Path]::GetFullPath((Join-Path $root $relative))
    if (-not $path.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Target escapes project' }
    if (-not (Test-Path -LiteralPath $path)) { continue }
    $item = Get-Item -LiteralPath $path -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refuse linked target: $relative" }
    # A linked ancestor could redirect an apparently contained target.
    $ancestor = $item.Parent
    while ($ancestor -and $ancestor.FullName.Length -gt $root.Length) {
        if ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked ancestor: $relative" }
        $ancestor = $ancestor.Parent
    }
    $all = @(Get-ChildItem -LiteralPath $path -Recurse -Force -ErrorAction Stop)
    $links = @($all | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
    foreach ($link in $links) {
        $suffix = $link.FullName.Substring($path.Length).Replace('\','/')
        if ($relative -notlike '.cpu-runtime/packaged-bootstrap-*' -or
            $suffix -notin @('/profile/local-data','/profile/engines/0.7.1-dev.3/python')) {
            throw "Unexpected link: $($link.FullName)"
        }
        $destination = [IO.Path]::GetFullPath([string]$link.Target[0])
        if ($destination -notin @((Join-Path $root '.cpu-runtime/local-install-acceptance/data'),
            (Join-Path $root '.cpu-runtime/local-install-acceptance/engine/python'))) {
            throw "Unexpected link destination: $destination"
        }
    }
    $files = @($all | Where-Object { -not $_.PSIsContainer })
    [pscustomobject]@{path=$relative;bytes=($files|Measure-Object Length -Sum).Sum;files=$files.Count;
        detach_links=@($links|ForEach-Object{$_.FullName.Substring($root.Length+1)})}
}
$plan = [pscustomobject]@{apply=[bool]$Apply;before_bytes=$beforeBytes;before_files=$beforeFiles.Count;
    unreadable_paths=$unreadableBefore;protected_roots=$protected;targets=@($inventory)}
$plan | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $reportRoot 'cleanup-plan.json') -Encoding UTF8
if (-not $Apply) { $inventory | Format-Table -AutoSize; return }
foreach ($entry in $inventory) {
    foreach ($link in $entry.detach_links) {
        # Non-recursive junction removal: never delete its target/data.
        [IO.Directory]::Delete((Join-Path $root $link), $false)
    }
    Remove-Item -LiteralPath (Join-Path $root $entry.path) -Recurse -Force -ErrorAction Stop
    Write-Output ('Removed: '+$entry.path)
}
$after = @(Get-Snapshot $protected)
$after | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $reportRoot 'protected-after.json') -Encoding UTF8
$difference = @(Compare-Object $before $after -Property path,bytes,sha256)
if ($difference.Count) { throw 'Protected experimental evidence changed; inspect snapshots immediately' }
$afterFiles = @(Get-PhysicalFiles $root)
$afterBytes = ($afterFiles | Measure-Object Length -Sum).Sum
$result = [pscustomobject]@{applied=$true;before_bytes=$beforeBytes;after_bytes=$afterBytes;
    target_bytes_removed=($inventory|Measure-Object bytes -Sum).Sum;before_files=$beforeFiles.Count;
    after_files=$afterFiles.Count;protected_files=$after.Count;protected_hash_differences=$difference.Count;
    removed=@($inventory);unreadable_paths=@($script:unreadable|Sort-Object -Unique);
    retained='A14 complete campaigns; both ABC generations including failures, prompts and plots; current corpus, models, user state, backups, .venv, shared OpenCode; retired desktop source';
    recovery='Deleted build environments can be rebuilt. Removed non-time-series image datasets require re-download. No recycle-bin recovery.'}
$result | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $reportRoot 'cleanup-result.json') -Encoding UTF8
$result | Select-Object before_bytes,after_bytes,target_bytes_removed,protected_files,protected_hash_differences | Format-List
