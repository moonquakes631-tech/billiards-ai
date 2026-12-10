param([string]$CondaExe)
$ErrorActionPreference = 'Stop'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw ("Command failed: {0} (exit {1})" -f $Executable, $LASTEXITCODE)
    }
}

Push-Location -LiteralPath $PSScriptRoot
$savedPath = $env:Path
$savedCache = $env:CONDA_PKGS_DIRS
$savedUserSite = $env:PYTHONNOUSERSITE
$savedNotices = $env:CONDA_NUMBER_CHANNEL_NOTICES
try {
    $env:PYTHONNOUSERSITE = '1'
    $prefix = Join-Path $PSScriptRoot '.conda'
    $python = Join-Path $prefix 'python.exe'
    $lock = Join-Path $PSScriptRoot 'conda-win-64.lock'
    $shaManifest = Get-Content -LiteralPath '.\samples\sha256.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($item in $shaManifest.PSObject.Properties) {
        $sample = Join-Path '.\samples' $item.Name
        if (-not (Test-Path -LiteralPath $sample -PathType Leaf)) {
            throw ("Sample is missing: " + $item.Name)
        }
        $actual = (Get-FileHash -LiteralPath $sample -Algorithm SHA256).Hash
        if ($actual -ne $item.Value) { throw ("Sample checksum did not match: " + $item.Name) }
    }
    Write-Host 'All four sample videos match the repository checksums.'

    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (-not $CondaExe) { $CondaExe = $env:CONDA_EXE }
        if (-not $CondaExe) {
            $command = Get-Command conda.exe -ErrorAction SilentlyContinue
            if ($command) { $CondaExe = $command.Source }
        }
        if (-not $CondaExe) {
            throw 'Open Anaconda Prompt in this folder and run setup.cmd, or pass -CondaExe to setup.ps1.'
        }
        $condaPath = (Resolve-Path -LiteralPath $CondaExe).Path
        $base = Split-Path -Parent (Split-Path -Parent $condaPath)
        $env:Path = "$base\Library\bin;$base\Scripts;$base;$savedPath"
        $env:CONDA_PKGS_DIRS = Join-Path ([IO.Path]::GetTempPath()) 'billiards-ai-conda-cache'
        $env:CONDA_NUMBER_CHANNEL_NOTICES = '0'
        Invoke-Checked $condaPath @('create', '--yes', '--prefix', $prefix, '--no-default-packages', '--file', $lock)
    }
    $env:Path = "$prefix\Library\bin;$prefix\Scripts;$savedPath"
    Invoke-Checked $python @('-B', '-c', 'import sys; assert sys.version_info[:3] == (3, 12, 16), sys.version')
    Invoke-Checked $python @('-B', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install', '--index-url', 'https://pypi.org/simple', '--only-binary=:all:', '-r', 'requirements.txt')
    Invoke-Checked $python @('-B', '-m', 'pip', 'check')
    Invoke-Checked $python @('-B', 'install_ffmpeg.py')
    Invoke-Checked $python @('-B', '-c', 'import cue_analysis, cue_contact, cv2, numpy, pandas, plotly, streamlit')
    Write-Host 'Setup complete. Start the application with the launcher in this folder.'
} finally {
    $env:Path = $savedPath
    $env:CONDA_PKGS_DIRS = $savedCache
    $env:PYTHONNOUSERSITE = $savedUserSite
    $env:CONDA_NUMBER_CHANNEL_NOTICES = $savedNotices
    Pop-Location
}
