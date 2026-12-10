<#
.SYNOPSIS
  Downloads Vox Studio's pretrained models from the GitHub release, joins split parts, verifies every SHA-256
  and installs them where each engine looks for them (Hugging Face cache layout).

.EXAMPLE
  ./tools/fetch_models.ps1                         # everything in models/manifest.json
  ./tools/fetch_models.ps1 -Models voxcpm2,faster-whisper-base-en
  ./tools/fetch_models.ps1 -List
#>
[CmdletBinding()]
param(
    [string[]]$Models,
    [switch]$List,
    [string]$Manifest = (Join-Path $PSScriptRoot '..\models\manifest.json'),
    [string]$Download = (Join-Path $env:TEMP 'VoxStudioModels')
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$m = Get-Content -Raw -LiteralPath $Manifest | ConvertFrom-Json
if ($List) {
    $m.models | ForEach-Object {
        '{0,-32} {1,8:N1} GB  {2,-11} {3}' -f $_.id, ($_.bytes / 1GB), $_.license, $_.use
    }
    return
}
$selected = if ($Models) { $m.models | Where-Object { $Models -contains $_.id } } else { $m.models }
if (-not $selected) { throw "No matching models. Use -List to see the ids." }
New-Item -ItemType Directory -Force -Path $Download | Out-Null
$gh = Get-Command gh -ErrorAction SilentlyContinue

function Get-Asset([string]$name, [string]$sha) {
    $file = Join-Path $Download $name
    if ((Test-Path $file) -and ((Get-FileHash -Algorithm SHA256 $file).Hash -eq $sha.ToUpper())) { return $file }
    if ($gh) {
        & gh release download $m.release --repo CrispyW0nton/Vox-Studio --pattern $name --dir $Download --clobber | Out-Null
    } else {
        Invoke-WebRequest -Uri ($m.download + $name) -OutFile $file
    }
    if ((Get-FileHash -Algorithm SHA256 $file).Hash -ne $sha.ToUpper()) { throw "Checksum mismatch: $name" }
    return $file
}

foreach ($model in $selected) {
    $root = [Environment]::ExpandEnvironmentVariables($model.install)
    if ($model.layout -eq 'hf') {
        $repoDir = Join-Path $root ('models--' + ($model.repo -replace '/', '--'))
        $target = Join-Path $repoDir "snapshots\$($model.revision)"
        New-Item -ItemType Directory -Force -Path (Join-Path $repoDir 'refs') | Out-Null
        Set-Content -NoNewline -Encoding ascii -LiteralPath (Join-Path $repoDir 'refs\main') -Value $model.revision
    } else {
        $target = $root
    }
    Write-Host ("{0}: {1:N1} GB -> {2}" -f $model.id, ($model.bytes / 1GB), $target)
    foreach ($f in $model.files) {
        $dest = Join-Path $target $f.path
        if ((Test-Path $dest) -and ((Get-Item $dest).Length -eq $f.bytes) -and
            ((Get-FileHash -Algorithm SHA256 $dest).Hash -eq $f.sha256.ToUpper())) {
            Write-Host "  ok    $($f.path)"
            continue
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
        $parts = foreach ($a in $f.assets) { Get-Asset $a.name $a.sha256 }
        $out = [IO.File]::Create($dest)
        try {
            foreach ($p in $parts) {
                $in = [IO.File]::OpenRead($p)
                try { $in.CopyTo($out) } finally { $in.Dispose() }
            }
        } finally { $out.Dispose() }
        if ((Get-FileHash -Algorithm SHA256 $dest).Hash -ne $f.sha256.ToUpper()) { throw "Checksum mismatch after join: $dest" }
        foreach ($p in $parts) { Remove-Item -LiteralPath $p }
        Write-Host "  added $($f.path)"
    }
}
Write-Host 'Done. Licences: models/licenses. Character voices are not part of this release.'
