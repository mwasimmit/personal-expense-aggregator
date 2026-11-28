# Personal Expense Aggregator - Windows setup
# Usage:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Write-Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }

if ($PSScriptRoot.Length -gt 120) {
    Write-Warning "This folder path is very long ($($PSScriptRoot.Length) characters). Windows may fail to load some libraries. Consider moving the project to a short path such as C:\code."
}

Write-Step "Checking Python"
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "Python was not found. Install Python 3.10+ from https://www.python.org/downloads/ (tick 'Add python.exe to PATH')." }
$version = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$version -lt [version]"3.10") { throw "Python $version found; 3.10 or newer is required." }
Write-Host "Python $version"

Write-Step "Creating virtual environment (.venv)"
if (-not (Test-Path .venv)) { python -m venv .venv }
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip --quiet
Write-Step "Installing the app (this takes a few minutes the first time)"
& $venvPy -m pip install -e . --quiet

Write-Step "Checking Ollama"
$model = "qwen2.5:3b"
try {
    $tags = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 5
    $names = $tags.models | ForEach-Object { $_.name }
    Write-Host "Ollama is running. Installed models: $($names -join ', ')"
    if ($names -notcontains $model) {
        $answer = Read-Host "Download the recommended model $model (~1.9 GB)? [Y/n]"
        if ($answer -eq "" -or $answer -match "^[Yy]") { ollama pull $model }
    }
} catch {
    Write-Warning "Ollama is not running. Install it from https://ollama.com/download, start it, then run: ollama pull $model"
}

Write-Step "Setup wizard"
& (Join-Path $PSScriptRoot ".venv\Scripts\expense-agg.exe") init

Write-Host "`nDone. Next time, activate the environment with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "Then:  expense-agg doctor --email   |   expense-agg fetch   |   expense-agg dashboard"
