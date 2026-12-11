# Native Windows supports the mock demo. Use bash setup.sh inside WSL2 Ubuntu for GPU setup.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
python -m venv .venv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host 'Mock setup done. Run .\.venv\Scripts\python.exe app.py --mock'
