# HR Policy ChatBot - Startup Script
# Run this from the hr-policy-chatbot directory

# 1. Copy .env.example to .env if it doesn't exist
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example — please add your ANTHROPIC_API_KEY before starting." -ForegroundColor Yellow
    exit 1
}

# 2. Create virtual environment if it doesn't exist
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv venv
}

# 3. Activate virtual environment
. .\venv\Scripts\Activate.ps1

# 4. Install dependencies
Write-Host "Installing dependencies..." -ForegroundColor Cyan
pip install -r requirements.txt --quiet

# 5. Start the server
Write-Host "Starting HR ChatBot on http://localhost:8000" -ForegroundColor Green
Write-Host "API docs: http://localhost:8000/docs" -ForegroundColor Green
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
