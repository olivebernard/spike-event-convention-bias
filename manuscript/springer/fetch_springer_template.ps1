param(
    [string]$Destination = (Join-Path $PSScriptRoot ".springer-template")
)

$ErrorActionPreference = "Stop"
$templateUrl = "https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12"
$expectedArchiveSha256 = "812e76dcaa9c28dc1bff1fb6065d51729b67d4ea140552a05088317414a3ecae"
$expectedFiles = @{
    "sn-jnl.cls" = "36d0c3273a59d48dc6a9c7b080dfa1ec50dc10229d8751568d1f2e490ffa5ecc"
    "bst\sn-mathphys-ay.bst" = "6a2306683997db76b5e58190acea4dac360c742044114f6a923a4380fbab9008"
}
$destinationPath = [System.IO.Path]::GetFullPath($Destination)
$temporaryRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    "springer-nature-template-" + [guid]::NewGuid().ToString("N")
)
$archivePath = Join-Path $temporaryRoot "sn-article-template.zip"
$extractPath = Join-Path $temporaryRoot "extracted"

try {
    New-Item -ItemType Directory -Force -Path $temporaryRoot, $extractPath, $destinationPath |
        Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri $templateUrl -OutFile $archivePath
    $archiveSha256 = (
        Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath
    ).Hash.ToLowerInvariant()
    if ($archiveSha256 -ne $expectedArchiveSha256) {
        throw "Official Springer Nature template archive hash changed: $archiveSha256"
    }

    Expand-Archive -LiteralPath $archivePath -DestinationPath $extractPath
    $templateRoot = Join-Path $extractPath "sn-article-template"
    foreach ($relativePath in $expectedFiles.Keys) {
        $source = Join-Path $templateRoot $relativePath
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Official template is missing $relativePath"
        }
        $sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $source).Hash.ToLowerInvariant()
        if ($sha256 -ne $expectedFiles[$relativePath]) {
            throw "Official template file hash changed for ${relativePath}: $sha256"
        }
    }

    Copy-Item -LiteralPath (Join-Path $templateRoot "sn-jnl.cls") `
        -Destination (Join-Path $destinationPath "sn-jnl.cls") -Force
    Copy-Item -LiteralPath (Join-Path $templateRoot "bst\sn-mathphys-ay.bst") `
        -Destination (Join-Path $destinationPath "sn-mathphys-ay.bst") -Force

    Write-Output "Fetched official Springer Nature article template v3.1 (December 2024)."
    Write-Output "Archive SHA256=$archiveSha256"
    Write-Output "Template files=$destinationPath"
}
finally {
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
