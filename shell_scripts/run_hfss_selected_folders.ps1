param(
    [string[]]$FolderNames,
    [ValidateRange(1, 2147483647)]
    [int]$MaxFiles,
    [switch]$MultiBounce,
    [switch]$Resume,
    [ValidateScript({ $_ -gt 0 -and $_ -lt [double]::PositiveInfinity })]
    [double]$HeightM = 5000,
    [switch]$FieldComponents
)

$ErrorActionPreference = 'Stop'

if (-not $FolderNames) {
    throw 'Pass at least one STL folder name with -FolderNames.'
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$stlRoot = Join-Path $repoRoot 'stl_files'
$folders = @(Get-ChildItem -LiteralPath $stlRoot -Directory | Where-Object {
    $_.Name -in $FolderNames -and
        (Get-ChildItem -LiteralPath $_.FullName -File -Filter '*.stl' | Select-Object -First 1)
} | Sort-Object Name)

$missing = @($FolderNames | Where-Object { $_ -notin $folders.Name })
if ($missing) {
    throw "STL folders missing or empty: $($missing -join ', ')"
}

$wrapperName = if ($MultiBounce) { 'run_hfss_multi_bounce.ps1' } else { 'run_hfss_single_bounce.ps1' }
$wrapper = Join-Path $PSScriptRoot $wrapperName
$batchArgs = @{ HeightM = $HeightM }
if ($PSBoundParameters.ContainsKey('MaxFiles')) {
    $batchArgs.MaxFiles = $MaxFiles
}
if ($Resume) {
    $batchArgs.Resume = $true
}
if ($FieldComponents) {
    $batchArgs.FieldComponents = $true
}
$failedFolders = @()
$exitCode = 0
foreach ($folder in $folders) {
    try {
        & $wrapper -StlDirectory $folder.FullName @batchArgs
        $folderExitCode = $LASTEXITCODE
    } catch {
        Write-Warning "Batch $($folder.Name) encountered an error. $($_.Exception.Message)"
        $folderExitCode = 1
    }
    if ($folderExitCode -ne 0) {
        $failedFolders += $folder.Name
        if ($exitCode -eq 0) {
            $exitCode = $folderExitCode
        }
    }
}

Write-Host "Processed $($folders.Count) STL folders."
if ($failedFolders) {
    Write-Warning "Folders with errors: $($failedFolders -join ', ')"
}
exit $exitCode
