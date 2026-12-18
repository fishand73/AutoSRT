#Requires -Version 5.1
<#
.SYNOPSIS
    Build a standard fnOS native .fpk installer package on Windows PowerShell.
.DESCRIPTION
    Uses official fnpack (v1.3.4) when available (env FNPACK_BIN, PATH, local cache, or auto-download
    from static2.fnnas.com), normalizing LF line endings on Linux scripts first, and outputs
    dist/autosrt-<version>-<platform>.fpk.
#>
param(
    [string]$FnpackBin = $env:FNPACK_BIN,
    [string]$CertPath = "",
    [string]$KeyPath = ""
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $RootDir "dist"
$StageRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("autosrt_fpk_" + [System.Guid]::NewGuid().ToString("N"))
$SrcStage = Join-Path $StageRoot "src"
$FnpackVersion = "1.3.4"
$FnpackUrl = "https://static2.fnnas.com/fnpack/fnpack-$FnpackVersion-windows-amd64"

function Get-ManifestValue([string]$Path, [string]$Key) {
    foreach ($line in (Get-Content -Path $Path -Encoding UTF8)) {
        if ($line -match "^\s*$Key\s*=\s*(.+?)\s*$") {
            return $Matches[1].Trim()
        }
    }
    return ""
}

function Convert-FileToLF([string]$FilePath) {
    $raw = [System.IO.File]::ReadAllText($FilePath, [System.Text.Encoding]::UTF8)
    $lf = $raw -replace "`r`n", "`n"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($FilePath, $lf, $utf8NoBom)
}

function Resolve-FnpackBinary([string]$ExplicitPath) {
    if ($ExplicitPath -and (Test-Path $ExplicitPath)) {
        return (Resolve-Path $ExplicitPath).Path
    }
    $fromPath = Get-Command fnpack -ErrorAction SilentlyContinue
    if ($fromPath) {
        return $fromPath.Source
    }
    $cacheDir = Join-Path $env:LOCALAPPDATA "fnpack"
    $cachedExe = Join-Path $cacheDir "fnpack-$FnpackVersion-windows-amd64.exe"
    if (Test-Path $cachedExe) {
        return $cachedExe
    }
    New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
    Write-Host "[build_fpk] Downloading official fnpack $FnpackVersion from fnnas.com..." -ForegroundColor Cyan
    & curl.exe -fL $FnpackUrl -o $cachedExe
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cachedExe)) {
        throw "Failed to download official fnpack from $FnpackUrl. You can manually download it and pass -FnpackBin <path>."
    }
    return $cachedExe
}

try {
    $ManifestSrc = Join-Path $RootDir "manifest"
    $AppName = Get-ManifestValue $ManifestSrc "appname"
    $Version = Get-ManifestValue $ManifestSrc "version"
    $Platform = Get-ManifestValue $ManifestSrc "platform"

    $FnpackExe = Resolve-FnpackBinary $FnpackBin
    Write-Host "[build_fpk] Using official fnpack: $FnpackExe" -ForegroundColor Cyan

    New-Item -ItemType Directory -Force -Path $DistDir, $SrcStage | Out-Null

    # Copy only clean fnOS package inputs into staging dir
    foreach ($entry in @("manifest", "ICON.PNG", "ICON_256.PNG", "app", "cmd", "config", "wizard")) {
        Copy-Item -Path (Join-Path $RootDir $entry) -Destination $SrcStage -Recurse -Force
    }

    # Strip dev/test caches from app/
    Get-ChildItem -Path (Join-Path $SrcStage "app") -Recurse -Force | Where-Object {
        $_.Name -in @("__pycache__", ".pytest_cache", "tests", "data", ".DS_Store") -or $_.Extension -eq ".pyc"
    } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

    # Guarantee LF line endings for Linux scripts, manifest, and JSON configs
    Convert-FileToLF (Join-Path $SrcStage "manifest")
    Get-ChildItem -Path (Join-Path $SrcStage "cmd") -File | ForEach-Object { Convert-FileToLF $_.FullName }
    Get-ChildItem -Path (Join-Path $SrcStage "config") -File | ForEach-Object { Convert-FileToLF $_.FullName }
    Get-ChildItem -Path (Join-Path $SrcStage "wizard") -File | ForEach-Object { Convert-FileToLF $_.FullName }
    Convert-FileToLF (Join-Path $SrcStage "app\ui\config")

    $BuildArgs = @("build", "-d", $SrcStage)
    if ($CertPath -and $KeyPath) {
        $BuildArgs += @("--cert", $CertPath, "--key", $KeyPath)
    } else {
        $BuildArgs += "--nosign"
    }

    Push-Location $StageRoot
    try {
        & $FnpackExe @BuildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "fnpack build exited with code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    $BuiltFpk = Join-Path $StageRoot "$AppName.fpk"
    if (-not (Test-Path $BuiltFpk)) {
        throw "fnpack did not produce expected artifact: $BuiltFpk"
    }

    $OutFpk = Join-Path $DistDir "$AppName-$Version-$Platform.fpk"
    Copy-Item -Path $BuiltFpk -Destination $OutFpk -Force

    $Info = Get-Item $OutFpk
    Write-Host "[build_fpk] SUCCESS: $($Info.FullName) ($([Math]::Round($Info.Length / 1KB, 1)) KB)" -ForegroundColor Green
}
finally {
    if (Test-Path $StageRoot) {
        Remove-Item -Recurse -Force $StageRoot -ErrorAction SilentlyContinue
    }
}
