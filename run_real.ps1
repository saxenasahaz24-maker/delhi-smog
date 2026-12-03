Set-Location $PSScriptRoot
if (-not (Test-Path "venv\Scripts\python.exe")) { python -m venv venv }
$py = "venv\Scripts\python.exe"
& $py -m pip install -q -r requirements.txt
$key = Read-Host "NASA FIRMS MAP_KEY (press Enter to skip if data\raw already has fire data)"
if ($key) { & $py build.py --firms-key $key } else { & $py build.py }
Start-Process "dashboard\site.html"
