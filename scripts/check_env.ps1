# Run the Python validator for OPENAI_API_KEY and show helpful instructions
# Usage: in PowerShell run: .\scripts\check_env.ps1

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "Python not found. Please install Python 3.x and ensure 'python' is on PATH." -ForegroundColor Yellow
    exit 1
}

Write-Host "Running python validator (scripts/validate_openai_key.py)..." -ForegroundColor Cyan
python .\scripts\validate_openai_key.py
$rc = $LASTEXITCODE

if ($rc -eq 0) {
    Write-Host "Validator result: OPENAI_API_KEY found and looks valid." -ForegroundColor Green
} elseif ($rc -eq 1) {
    Write-Host "Validator result: OPENAI_API_KEY not found in environment or .env." -ForegroundColor Yellow
} else {
    Write-Host "Validator result: OPENAI_API_KEY present but may not look valid (format check failed)." -ForegroundColor Magenta
}

Write-Host "`nQuick ways to set the key (local session only):" -ForegroundColor Cyan
Write-Host "# 1) Temporary - set for this PowerShell session (visible input):" -ForegroundColor Gray
Write-Host "  $env:OPENAI_API_KEY = 'sk-...'" -ForegroundColor White

Write-Host "`n# 2) Using a .env file (recommended for local dev, do NOT commit):" -ForegroundColor Gray
Write-Host "  Copy .env.example to .env and edit the OPENAI_API_KEY line." -ForegroundColor White

Write-Host "`nNote: Avoid echoing your key in public logs or committing it to version control." -ForegroundColor Yellow
