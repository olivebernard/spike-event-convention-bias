param(
    [switch]$SkipSetup,
    [string]$GitPath = "",
    [string]$UvPath = "",
    [string]$TectonicPath = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repository = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$gitExecutable = $null
if ($GitPath) {
    if (-not (Test-Path -LiteralPath $GitPath -PathType Leaf)) {
        throw "The requested Git executable does not exist: $GitPath"
    }
    $gitExecutable = (Resolve-Path -LiteralPath $GitPath).Path
}
else {
    $gitCandidates = @(
        "C:\Program Files\Git\cmd\git.exe",
        "C:\Program Files\Git\bin\git.exe",
        "C:\Program Files (x86)\Git\cmd\git.exe",
        "C:\Program Files (x86)\Git\bin\git.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
    if ($gitCandidates.Count -gt 0) {
        $gitExecutable = (Resolve-Path -LiteralPath $gitCandidates[0]).Path
    }
}
if ($null -eq $gitExecutable) {
    throw "Git was not found in a trusted system location. Pass -GitPath explicitly."
}

$uvExecutable = $null
if ($UvPath) {
    if (-not (Test-Path -LiteralPath $UvPath -PathType Leaf)) {
        throw "The requested uv executable does not exist: $UvPath"
    }
    $uvExecutable = (Resolve-Path -LiteralPath $UvPath).Path
}
else {
    $uvCandidates = @(
        Get-ChildItem `
            -Path (Join-Path $env:APPDATA "Python\Python*\Scripts\uv.exe") `
            -File `
            -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending |
            Select-Object -ExpandProperty FullName
    )
    if ($uvCandidates.Count -gt 0) {
        $uvExecutable = $uvCandidates[0]
    }
}
if ($null -eq $uvExecutable) {
    throw "uv was not found in its expected user installation directory. Pass -UvPath explicitly."
}

function Assert-NativeSuccess {
    param([string]$Step)
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Resolve-LastOutputPath {
    param(
        [object[]]$Output,
        [string]$Step
    )
    $candidate = ($Output | Select-Object -Last 1).ToString().Trim()
    if (-not (Test-Path -LiteralPath $candidate)) {
        throw "$Step did not return an existing artifact path: $candidate"
    }
    return (Resolve-Path -LiteralPath $candidate).Path
}

$previousGitExecutable = $env:SPIKEBIAS_GIT_EXECUTABLE
$env:SPIKEBIAS_GIT_EXECUTABLE = $gitExecutable
Push-Location $repository
try {
    $dirty = @(& $gitExecutable status --porcelain --untracked-files=normal)
    Assert-NativeSuccess "Git status"
    if ($dirty.Count -ne 0) {
        throw "Full reproduction requires a clean Git worktree."
    }

    if (-not $SkipSetup) {
        & $uvExecutable sync --frozen --extra dev
        Assert-NativeSuccess "Locked environment setup"
    }

    & $uvExecutable run ruff check src tests scripts validation
    Assert-NativeSuccess "Ruff"

    & $uvExecutable run pytest -q
    Assert-NativeSuccess "Test suite"

    & $uvExecutable run spikebias smoke
    Assert-NativeSuccess "Analytic smoke controls"

    $manifestOutput = @(
        & $uvExecutable run spikebias reproduce `
            --config configs/confirmatory.yaml `
            --output-root results/raw
    )
    Assert-NativeSuccess "Confirmatory run"
    $rawManifest = Resolve-LastOutputPath $manifestOutput "Confirmatory run"
    $runId = Split-Path (Split-Path $rawManifest -Parent) -Leaf

    $rerunOutput = @(
        & $uvExecutable run spikebias validate-rerun `
            --baseline-manifest $rawManifest `
            --config configs/confirmatory.yaml `
            --repository $repository `
            --output-root results/raw
    )
    Assert-NativeSuccess "Governed rerun"
    $rerunReport = Resolve-LastOutputPath $rerunOutput "Governed rerun"

    $derivedDirectory = Join-Path $repository "results\derived\$runId"
    if (Test-Path -LiteralPath $derivedDirectory) {
        throw "Fresh derived destination already exists: $derivedDirectory"
    }
    $analysisOutput = @(
        & $uvExecutable run python scripts/analyze_run.py `
            --manifest $rawManifest `
            --derived-dir $derivedDirectory `
            --repository-root $repository
    )
    Assert-NativeSuccess "Confirmatory analysis"
    $analysisManifest = Resolve-LastOutputPath $analysisOutput "Confirmatory analysis"

    $edgeDirectory = Join-Path $repository "results\exploratory\edge-censor-$runId"
    if (Test-Path -LiteralPath $edgeDirectory) {
        throw "Fresh exploratory destination already exists: $edgeDirectory"
    }
    & $uvExecutable run python validation/edge_censor_sensitivity.py `
        --write `
        --repository-root $repository `
        --raw-manifest $rawManifest `
        --analysis-manifest $analysisManifest `
        --derived-dir $derivedDirectory `
        --output-dir $edgeDirectory
    Assert-NativeSuccess "Exploratory edge sensitivity"
    $edgeManifest = (Resolve-Path (Join-Path $edgeDirectory "manifest.json")).Path

    $endpointDirectory = Join-Path $repository "results\validation\endpoint-coverage-$runId"
    if (Test-Path -LiteralPath $endpointDirectory) {
        throw "Fresh endpoint-coverage destination already exists: $endpointDirectory"
    }
    & $uvExecutable run python validation/endpoint_coverage_audit.py `
        --repository-root $repository `
        --raw-manifest $rawManifest `
        --analysis-manifest $analysisManifest `
        --output-dir $endpointDirectory
    Assert-NativeSuccess "Endpoint coverage audit"
    $endpointManifest = (
        Resolve-Path (Join-Path $endpointDirectory "manifest.json")
    ).Path

    $referenceDirectory = Join-Path `
        $repository `
        "results\validation\reference-characterization-$runId"
    if (Test-Path -LiteralPath $referenceDirectory) {
        throw "Fresh reference-characterization destination already exists: $referenceDirectory"
    }
    & $uvExecutable run python validation/reference_characterization.py `
        --repository-root $repository `
        --raw-manifest $rawManifest `
        --models-config configs/models.yaml `
        --output-dir $referenceDirectory
    Assert-NativeSuccess "Reference characterization"
    $referenceManifest = (
        Resolve-Path (Join-Path $referenceDirectory "manifest.json")
    ).Path

    $boundaryDirectory = Join-Path `
        $repository `
        "results\exploratory\numerical-boundary-$runId"
    if (Test-Path -LiteralPath $boundaryDirectory) {
        throw "Fresh numerical-boundary destination already exists: $boundaryDirectory"
    }
    & $uvExecutable run python validation/numerical_boundary_sensitivity.py `
        --repository-root $repository `
        --raw-manifest $rawManifest `
        --analysis-manifest $analysisManifest `
        --output-dir $boundaryDirectory
    Assert-NativeSuccess "Numerical boundary audit"
    $boundaryManifest = (
        Resolve-Path (Join-Path $boundaryDirectory "manifest.json")
    ).Path

    $gridPhaseDirectory = Join-Path `
        $repository `
        "results\exploratory\grid-phase-$runId"
    if (Test-Path -LiteralPath $gridPhaseDirectory) {
        throw "Fresh grid-phase destination already exists: $gridPhaseDirectory"
    }
    & $uvExecutable run python validation/grid_phase_sensitivity.py `
        --write `
        --raw-manifest $rawManifest `
        --config configs/confirmatory.yaml `
        --models configs/models.yaml `
        --output-dir $gridPhaseDirectory
    Assert-NativeSuccess "Grid-phase sensitivity audit"
    $gridPhaseManifest = (
        Resolve-Path (Join-Path $gridPhaseDirectory "manifest.json")
    ).Path

    $timingCutoffDirectory = Join-Path `
        $repository `
        "results\robustness\timing-cutoff-$runId"
    if (Test-Path -LiteralPath $timingCutoffDirectory) {
        throw "Fresh timing-cutoff destination already exists: $timingCutoffDirectory"
    }
    & $uvExecutable run python validation/timing_cutoff_sensitivity.py `
        --write `
        --ledger (Join-Path $derivedDirectory "pairwise_comparisons.csv") `
        --output-dir $timingCutoffDirectory
    Assert-NativeSuccess "Post-audit timing-cutoff sensitivity"
    $timingCutoffManifest = (
        Resolve-Path (Join-Path $timingCutoffDirectory "manifest.json")
    ).Path

    $gridSupportDirectory = Join-Path `
        $repository `
        "results\robustness\grid-phase-support-$runId"
    if (Test-Path -LiteralPath $gridSupportDirectory) {
        throw "Fresh guarded grid-support destination already exists: $gridSupportDirectory"
    }
    & $uvExecutable run python validation/grid_support_sensitivity.py `
        --write `
        --raw-manifest $rawManifest `
        --config configs/confirmatory.yaml `
        --models configs/models.yaml `
        --output-dir $gridSupportDirectory
    Assert-NativeSuccess "Post-audit guarded grid-support analysis"
    $gridSupportManifest = (
        Resolve-Path (Join-Path $gridSupportDirectory "manifest.json")
    ).Path

    $independentGuardedDirectory = Join-Path `
        $repository `
        "results\robustness\grid-phase-guarded-independent-$runId"
    if (Test-Path -LiteralPath $independentGuardedDirectory) {
        throw "Fresh independent guarded destination already exists: $independentGuardedDirectory"
    }
    & $uvExecutable run python validation/guarded_phase_independent.py `
        --write `
        --raw-manifest $rawManifest `
        --config configs/confirmatory.yaml `
        --models configs/models.yaml `
        --output-dir $independentGuardedDirectory
    Assert-NativeSuccess "Independent guarded grid-support reconstruction"
    $independentGuardedManifest = (
        Resolve-Path (Join-Path $independentGuardedDirectory "manifest.json")
    ).Path

    $guardedCrosscheckDirectory = Join-Path `
        $repository `
        "results\robustness\grid-phase-crosscheck-$runId"
    if (Test-Path -LiteralPath $guardedCrosscheckDirectory) {
        throw "Fresh guarded cross-check destination already exists: $guardedCrosscheckDirectory"
    }
    & $uvExecutable run python validation/compare_guarded_phase_implementations.py `
        --write `
        --primary-dir $gridSupportDirectory `
        --independent-dir $independentGuardedDirectory `
        --output-dir $guardedCrosscheckDirectory
    Assert-NativeSuccess "Exact guarded implementation cross-check"
    $guardedCrosscheckManifest = (
        Resolve-Path (Join-Path $guardedCrosscheckDirectory "manifest.json")
    ).Path

    & $uvExecutable run python scripts/build_publication_artifacts.py `
        --repository-root $repository `
        --raw-manifest $rawManifest `
        --analysis-manifest $analysisManifest `
        --derived-dir $derivedDirectory `
        --rerun-report $rerunReport `
        --edge-sensitivity-manifest $edgeManifest `
        --endpoint-coverage-manifest $endpointManifest `
        --reference-characterization-manifest $referenceManifest `
        --numerical-boundary-manifest $boundaryManifest `
        --grid-phase-manifest $gridPhaseManifest `
        --verify-determinism
    Assert-NativeSuccess "Publication artifact build"

    & $uvExecutable run python validation/timing_cutoff_sensitivity.py --check
    Assert-NativeSuccess "Archived timing-cutoff artifact check"
    & $uvExecutable run python validation/grid_support_sensitivity.py --check
    Assert-NativeSuccess "Archived guarded grid-support artifact check"
    & $uvExecutable run python validation/guarded_phase_independent.py --check
    Assert-NativeSuccess "Archived independent guarded artifact check"
    & $uvExecutable run python validation/compare_guarded_phase_implementations.py --check
    Assert-NativeSuccess "Archived guarded cross-check artifact check"
    & $uvExecutable run python scripts/build_biological_cybernetics_figures.py --check
    Assert-NativeSuccess "Biological Cybernetics figure artifact check"

    $buildScript = Join-Path $repository "manuscript\springer\build.ps1"
    $buildArguments = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", $buildScript,
        "-UvPath", $uvExecutable,
        "-VerifySemantics"
    )
    if ($TectonicPath) {
        $buildArguments += @("-TectonicPath", $TectonicPath)
    }
    $powerShellExecutable = (Get-Process -Id $PID).Path
    & $powerShellExecutable @buildArguments
    Assert-NativeSuccess "Canonical Springer manuscript build"

    Write-Output "REPRODUCTION_COMPLETE"
    Write-Output "raw_manifest=$rawManifest"
    Write-Output "rerun_report=$rerunReport"
    Write-Output "analysis_manifest=$analysisManifest"
    Write-Output "edge_manifest=$edgeManifest"
    Write-Output "endpoint_manifest=$endpointManifest"
    Write-Output "reference_manifest=$referenceManifest"
    Write-Output "boundary_manifest=$boundaryManifest"
    Write-Output "grid_phase_manifest=$gridPhaseManifest"
    Write-Output "timing_cutoff_manifest=$timingCutoffManifest"
    Write-Output "grid_support_manifest=$gridSupportManifest"
    Write-Output "independent_guarded_manifest=$independentGuardedManifest"
    Write-Output "guarded_crosscheck_manifest=$guardedCrosscheckManifest"
    Write-Output "manuscript_main=$(Join-Path $repository 'manuscript\springer\build\sn-manuscript.pdf')"
    Write-Output "manuscript_online_resource=$(Join-Path $repository 'manuscript\springer\build\online-resource.pdf')"
    Write-Output "submission_source=$(Join-Path $repository 'manuscript\springer\build\biological-cybernetics-source.zip')"
}
finally {
    Pop-Location
    $env:SPIKEBIAS_GIT_EXECUTABLE = $previousGitExecutable
}
