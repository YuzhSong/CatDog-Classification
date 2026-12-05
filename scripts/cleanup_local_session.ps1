# Run manually after reviewing docs/evidence/phase1/cleanup-plan.json.
# This script is not run by the assistant: automated deletion was blocked.
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$evidence = Join-Path $repo 'docs\evidence\phase1'
$plan = Get-Content -LiteralPath (Join-Path $evidence 'cleanup-plan.json') -Raw | ConvertFrom-Json
if (-not (Test-Path -LiteralPath (Join-Path $evidence 'verification\4090_timing_report.json'))) {
    throw 'Preserved verification evidence is missing. No files were removed.'
}
$allowed = @(
    $repo,
    'C:\Users\34755\AppData\Local\uv\cache',
    'C:\Users\34755\.cache\torch\hub\checkpoints',
    'C:\Users\34755\.cache\huggingface\hub',
    'C:\Users\34755\AppData\Local\Temp'
)
# Check every absolute target before deleting anything.
foreach ($entry in $plan.Targets) {
    $path = [IO.Path]::GetFullPath($entry.Path)
    $inside = $false
    foreach ($base in $allowed) {
        if ($path.StartsWith($base.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            $inside = $true
        }
    }
    if (-not $inside -or $path -ne $entry.Path) { throw "Invalid target: $path" }
    if ($path.StartsWith($repo + '\docs\', [StringComparison]::OrdinalIgnoreCase) -or
        $path -eq (Join-Path $repo '.git') -or $path -eq (Join-Path $repo 'ssh.md')) {
        throw "Protected target: $path"
    }
}
$before = @(Get-PSDrive C,D | ForEach-Object { @{ Drive=$_.Name; FreeBytes=$_.Free } })
$results = @()
foreach ($entry in $plan.Targets) {
    if (-not (Test-Path -LiteralPath $entry.Path)) {
        $results += @{ Path=$entry.Path; Status='already_absent' }
        continue
    }
    $item = Get-Item -LiteralPath $entry.Path -Force
    if ($item.CreationTimeUtc.Ticks.ToString() -ne $entry.CreatedUtcTicks -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        $results += @{ Path=$entry.Path; Status='skipped_identity_changed' }
        continue
    }
    try {
        if ($entry.Directory) { Remove-Item -LiteralPath $entry.Path -Recurse -Force }
        else { Remove-Item -LiteralPath $entry.Path -Force }
        $results += @{ Path=$entry.Path; Status='removed' }
    } catch {
        $results += @{ Path=$entry.Path; Status='failed'; Error=$_.Exception.Message }
    }
}
$after = @(Get-PSDrive C,D | ForEach-Object { @{ Drive=$_.Name; FreeBytes=$_.Free } })
@{ ExecutedAt=(Get-Date -Format o); Before=$before; After=$after; Results=$results } |
    ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath (Join-Path $evidence 'cleanup-result.json') -Encoding utf8
foreach ($drive in @('C','D')) {
    $a = $after | Where-Object Drive -eq $drive
    $b = $before | Where-Object Drive -eq $drive
    Write-Host ('{0}: free space change {1:N2} GiB' -f $drive, (($a.FreeBytes-$b.FreeBytes)/1GB))
}
Write-Host 'Result: docs/evidence/phase1/cleanup-result.json'
if (@($results | Where-Object Status -eq 'failed').Count) { exit 1 }
