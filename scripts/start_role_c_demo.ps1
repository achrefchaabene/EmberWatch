param([int]$Port=8002)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
$demoPython=Join-Path $projectRoot '.venv\Scripts\python.exe'
if(-not(Test-Path -LiteralPath $demoPython)){throw 'Environnement .venv absent : consulter docs/ROLE_C_RUNBOOK_AR_FR.md'}
$required=@('artifacts/tunisia_forecast_latest.json','artifacts/tunisia_forecast_alerts.geojson','artifacts/hpwren/image_manifest.json','artifacts/hpwren/boucher_hill_north.jpg')
foreach($file in $required){if(-not(Test-Path -LiteralPath (Join-Path $projectRoot $file))){throw "Fichier requis absent : $file"}}
Push-Location $projectRoot
try{& $demoPython -m uvicorn src.api.main:app --host 127.0.0.1 --port $Port}
finally{Pop-Location}
