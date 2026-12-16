$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.\.conda\python.exe'
if (!(Test-Path $python)) { throw 'Run setup.cmd before installing MediaPipe support.' }
$envPath = '.venv-pose'
& $python -m venv $envPath
if ($LASTEXITCODE -ne 0) { throw 'Could not create the MediaPipe environment.' }
$posePython = Join-Path $envPath 'Scripts\python.exe'
& $posePython -m pip install 'mediapipe==0.10.32'
if ($LASTEXITCODE -ne 0) { throw 'Could not install MediaPipe.' }
New-Item -ItemType Directory -Force -Path 'tools\mediapipe' | Out-Null
$model = 'tools\mediapipe\face_landmarker.task'
if (!(Test-Path -LiteralPath $model)) {
    $url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$model.download"
    Move-Item -Force -LiteralPath "$model.download" -Destination $model
}
& $posePython -B face_worker.py --check
if ($LASTEXITCODE -ne 0) { throw 'MediaPipe could not load the pose model.' }
Write-Host 'MediaPipe face support is ready. Reload the app.'
