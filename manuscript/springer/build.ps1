param(
    [string]$TectonicPath = "",
    [string]$UvPath = "",
    [switch]$VerifySemantics
)

$ErrorActionPreference = "Stop"
$sourceRoot = $PSScriptRoot
$templateRoot = Join-Path $sourceRoot ".springer-template"
$outputRoot = Join-Path $sourceRoot "build"
$fetchScript = Join-Path $sourceRoot "fetch_springer_template.ps1"
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $sourceRoot "..\.."))
$qaScript = Join-Path $repositoryRoot "scripts\validate_springer_pdfs.py"
$zipScript = Join-Path $repositoryRoot "scripts\build_deterministic_directory_zip.py"
$figureSourceRoot = Join-Path $sourceRoot "generated\biological-cybernetics"
$documents = @("sn-manuscript.tex", "online-resource.tex")
$figurePdfs = @(
    "figure1_operating_map.pdf",
    "figure2_cutoff_support.pdf",
    "figure3_event_examples.pdf",
    "figure_s1_worst_pair_envelope.pdf",
    "figure_s2_timing_sampling.pdf",
    "figure_s3_constructed_controls.pdf"
)
$figureEps = $figurePdfs | ForEach-Object {
    [System.IO.Path]::ChangeExtension($_, ".eps")
}
$assets = @("references.bib") + $figurePdfs + $figureEps

if (-not $UvPath) {
    $uvCandidates = @(
        Get-ChildItem `
            -Path (Join-Path $env:APPDATA "Python\Python*\Scripts\uv.exe") `
            -File `
            -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending |
            Select-Object -ExpandProperty FullName
    )
    if ($uvCandidates.Count -gt 0) {
        $UvPath = $uvCandidates[0]
    }
}
if (-not $UvPath -or -not (Test-Path -LiteralPath $UvPath -PathType Leaf)) {
    throw "uv was not found in its expected user installation directory. Pass -UvPath explicitly."
}
$UvPath = (Resolve-Path -LiteralPath $UvPath).Path

if (-not $TectonicPath) {
    $candidate = Get-ChildItem `
        -Path (Join-Path $env:LOCALAPPDATA "Programs\Tectonic-*\tectonic.exe") `
        -File -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1 -ExpandProperty FullName
    if (-not $candidate) {
        throw "Tectonic not found. Pass -TectonicPath with an explicit executable."
    }
    $TectonicPath = $candidate
}
if (-not (Test-Path -LiteralPath $TectonicPath -PathType Leaf)) {
    throw "Tectonic executable does not exist: $TectonicPath"
}

& $fetchScript -Destination $templateRoot | Write-Output
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null

$temporaryRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    "spike-event-springer-build-" + [guid]::NewGuid().ToString("N")
)
$previousEpoch = $env:SOURCE_DATE_EPOCH
$env:SOURCE_DATE_EPOCH = "1785283200"

function Invoke-SpringerCompile {
    param(
        [string]$WorkingRoot,
        [string]$RunLabel
    )
    $runOutput = Join-Path $WorkingRoot $RunLabel
    New-Item -ItemType Directory -Force -Path $runOutput | Out-Null
    $hashes = @{}
    foreach ($document in $documents) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($document)
        $stdout = Join-Path $runOutput "$stem.stdout.log"
        $stderr = Join-Path $runOutput "$stem.stderr.log"
        $process = Start-Process -FilePath $TectonicPath `
            -ArgumentList @("--untrusted", "--keep-logs", "--outdir", $runOutput, $document) `
            -WorkingDirectory $WorkingRoot -WindowStyle Hidden `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
            -Wait -PassThru
        if ($process.ExitCode -ne 0) {
            Get-Content -LiteralPath $stdout, $stderr | ForEach-Object { Write-Host $_ }
            throw "Tectonic failed for $document with exit code $($process.ExitCode)."
        }
        $blocking = @(
            Get-Content -LiteralPath $stdout, $stderr |
                Select-String -Pattern (
                    "Citation .* undefined|Reference .* undefined|" +
                    "There were undefined references|Overfull \\hbox|" +
                    "LaTeX Error|Emergency stop"
                )
        )
        if ($blocking.Count -ne 0) {
            $blocking | ForEach-Object { Write-Host $_ }
            throw "Blocking LaTeX diagnostic for $document."
        }
        $pdf = Join-Path $runOutput "$stem.pdf"
        if (-not (Test-Path -LiteralPath $pdf -PathType Leaf)) {
            throw "Expected PDF was not produced: $pdf"
        }
        $hashes[$stem] = (Get-FileHash -Algorithm SHA256 -LiteralPath $pdf).Hash.ToLowerInvariant()
    }
    return $hashes
}

try {
    New-Item -ItemType Directory -Force -Path $temporaryRoot | Out-Null
    foreach ($document in $documents) {
        Copy-Item -LiteralPath (Join-Path $sourceRoot $document) `
            -Destination (Join-Path $temporaryRoot $document)
    }
    Copy-Item -LiteralPath (Join-Path $sourceRoot "references.bib") `
        -Destination (Join-Path $temporaryRoot "references.bib")
    foreach ($asset in ($figurePdfs + $figureEps)) {
        Copy-Item -LiteralPath (Join-Path $figureSourceRoot $asset) `
            -Destination (Join-Path $temporaryRoot $asset)
    }
    Copy-Item -LiteralPath (Join-Path $templateRoot "sn-jnl.cls") `
        -Destination (Join-Path $temporaryRoot "sn-jnl.cls")
    Copy-Item -LiteralPath (Join-Path $templateRoot "sn-mathphys-ay.bst") `
        -Destination (Join-Path $temporaryRoot "sn-mathphys-ay.bst")

    $first = Invoke-SpringerCompile -WorkingRoot $temporaryRoot -RunLabel "first"
    if ($VerifySemantics) {
        $second = Invoke-SpringerCompile -WorkingRoot $temporaryRoot -RunLabel "second"
        $qaReport = Join-Path $temporaryRoot "semantic-qa.json"
        $qaArguments = @(
            "run", "--project", $repositoryRoot, "python", $qaScript,
            "--first-dir", (Join-Path $temporaryRoot "first"),
            "--second-dir", (Join-Path $temporaryRoot "second"),
            "--report", $qaReport
        )
        foreach ($document in $documents) {
            $qaArguments += @(
                "--document",
                [System.IO.Path]::GetFileNameWithoutExtension($document)
            )
        }
        foreach ($figure in $figurePdfs) {
            $qaArguments += @("--figure", (Join-Path $temporaryRoot $figure))
        }
        & $UvPath @qaArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Semantic PDF and artwork QA failed."
        }
        Copy-Item -LiteralPath $qaReport `
            -Destination (Join-Path $outputRoot "semantic-qa.json") -Force
    }

    foreach ($stem in $first.Keys) {
        $firstOutput = Join-Path $temporaryRoot "first"
        foreach ($extension in @("pdf", "log", "blg", "bbl", "stdout.log", "stderr.log")) {
            $candidate = Join-Path $firstOutput "$stem.$extension"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                Copy-Item -LiteralPath $candidate -Destination $outputRoot -Force
            }
        }
    }

    $submissionRoot = Join-Path $temporaryRoot "submission"
    New-Item -ItemType Directory -Force -Path $submissionRoot | Out-Null
    foreach ($path in ($documents + $assets + @("sn-jnl.cls", "sn-mathphys-ay.bst"))) {
        Copy-Item -LiteralPath (Join-Path $temporaryRoot $path) `
            -Destination (Join-Path $submissionRoot $path)
    }
    foreach ($document in $documents) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($document)
        Copy-Item -LiteralPath (Join-Path $temporaryRoot "first\$stem.pdf") `
            -Destination (Join-Path $submissionRoot "$stem.pdf")
    }
    $sourceEntries = @(
        Get-ChildItem -LiteralPath $submissionRoot -File |
            Sort-Object Name |
            ForEach-Object {
                [ordered]@{
                    bytes = $_.Length
                    path = $_.Name
                    sha256 = (
                        Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName
                    ).Hash.ToLowerInvariant()
                }
            }
    )
    $sourceManifest = [ordered]@{
        schema_version = 1
        status = "VALIDATED_SPRINGER_SOURCE"
        document_class = "sn-jnl"
        options = @("pdflatex", "iicol", "sn-mathphys-ay")
        files = $sourceEntries
    }
    $sourceManifestPath = Join-Path $submissionRoot "submission-manifest.json"
    $sourceManifestJson = (
        $sourceManifest | ConvertTo-Json -Depth 8
    ).Replace("`r`n", "`n")
    [System.IO.File]::WriteAllText(
        $sourceManifestPath,
        $sourceManifestJson + "`n",
        [System.Text.UTF8Encoding]::new($false)
    )
    Copy-Item -LiteralPath $sourceManifestPath `
        -Destination (Join-Path $outputRoot "submission-manifest.json") -Force
    $submissionZip = Join-Path $outputRoot "biological-cybernetics-source.zip"
    & $UvPath run --project $repositoryRoot python $zipScript `
        --source-dir $submissionRoot --output $submissionZip
    if ($LASTEXITCODE -ne 0) {
        throw "Deterministic Springer source ZIP construction failed."
    }

    foreach ($entry in $first.GetEnumerator() | Sort-Object Name) {
        Write-Output "$($entry.Name).pdf SHA256=$($entry.Value)"
    }
    Write-Output "Submission source=$submissionZip"
    Write-Output (
        "Submission SHA256=" +
        (Get-FileHash -Algorithm SHA256 -LiteralPath $submissionZip).Hash.ToLowerInvariant()
    )
}
finally {
    $env:SOURCE_DATE_EPOCH = $previousEpoch
    if (Test-Path -LiteralPath $temporaryRoot) {
        $resolvedTemporary = [System.IO.Path]::GetFullPath($temporaryRoot)
        $resolvedTempBase = [System.IO.Path]::GetFullPath(
            [System.IO.Path]::GetTempPath()
        ).TrimEnd([System.IO.Path]::DirectorySeparatorChar) +
            [System.IO.Path]::DirectorySeparatorChar
        if (-not $resolvedTemporary.StartsWith(
            $resolvedTempBase,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
            throw "Refusing to remove unexpected temporary path: $resolvedTemporary"
        }
        Remove-Item -LiteralPath $resolvedTemporary -Recurse -Force
    }
}
