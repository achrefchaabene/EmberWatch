param([int]$Port=8004,[string]$PythonExecutable='')
$ErrorActionPreference='Stop'
$recetteRoot=Split-Path -Parent $PSScriptRoot
if(-not $PythonExecutable){$PythonExecutable=Join-Path $recetteRoot '.venv\Scripts\python.exe'}
if(-not(Test-Path -LiteralPath $PythonExecutable)){throw 'Indiquer -PythonExecutable avec le Python de votre environnement API.'}
$env:EMBERWATCH_REVIEW_DB=Join-Path $recetteRoot 'artifacts\runtime\recette_20261217.sqlite3'
Write-Output "Recette locale : http://127.0.0.1:$Port/"
Write-Output "Base conservée : $env:EMBERWATCH_REVIEW_DB"
Push-Location $recetteRoot
try { & $PythonExecutable -m uvicorn src.api.main:app --host 127.0.0.1 --port $Port }
finally { Pop-Location }
