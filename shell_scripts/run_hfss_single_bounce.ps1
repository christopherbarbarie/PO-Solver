param(
    [string]$StlDirectory = '.\stl_files\H_0p3_sigma_0p3_h_500_seed_23',
    [ValidateRange(1, 2147483647)]
    [int]$MaxFiles,
    [switch]$Resume,
    [ValidateScript({ $_ -gt 0 -and $_ -lt [double]::PositiveInfinity })]
    [double]$HeightM = 5000,
    [switch]$FieldComponents
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
$batchTimer = [System.Diagnostics.Stopwatch]::StartNew()
$batchExitCode = 1
try {
    $stlFolder = Get-Item -LiteralPath $StlDirectory
    if (-not $stlFolder.PSIsContainer) {
        throw "Expected an STL directory. Received $StlDirectory."
    }

    $outputDir = Join-Path 'hfss_data' "$($stlFolder.Name)_single_bounce"
    $hfssArgs = @(
        '.\run_hfss_sbr.py'
        $stlFolder.FullName
        '--height-m', ($HeightM.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
        '--max-bounces', '1'
        '--ptd-utd', 'off'
        '--field', 'scattered'
        '--output-dir', $outputDir
    )
    if ($PSBoundParameters.ContainsKey('MaxFiles')) {
        $hfssArgs += '--max-files', "$MaxFiles"
    }
    if ($Resume) {
        $hfssArgs += '--resume'
    }
    if ($FieldComponents) {
        $hfssArgs += '--field-components'
    }

    Write-Host "Starting $($stlFolder.Name)"
    uv run python @hfssArgs
    $batchExitCode = $LASTEXITCODE
} finally {
    $batchTimer.Stop()
    Pop-Location
    if ($batchExitCode -eq 0) {
        Write-Host ("HFSS batch finished in {0:F1} s." -f $batchTimer.Elapsed.TotalSeconds)
    } else {
        Write-Host ("HFSS batch failed after {0:F1} s (exit code {1})." -f $batchTimer.Elapsed.TotalSeconds, $batchExitCode)
    }
}
exit $batchExitCode
