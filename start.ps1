<#
.SYNOPSIS
    Starts both the backend (FastAPI) and frontend (Vite) in the background,
    streaming their combined output into this terminal with colour-coded prefixes.

.USAGE
    From VS Code integrated terminal:
        .\start.ps1

    Or double-click start.bat which calls this script automatically.
#>

$Root = $PSScriptRoot

# ── Colour helpers ────────────────────────────────────────────────────────────
function Info  ($msg) { Write-Host $msg -ForegroundColor Cyan    }
function Warn  ($msg) { Write-Host $msg -ForegroundColor Yellow  }
function Ok    ($msg) { Write-Host $msg -ForegroundColor Green   }
function BE    ($msg) { Write-Host "[BE] $msg" -ForegroundColor Blue  }
function FE    ($msg) { Write-Host "[FE] $msg" -ForegroundColor Magenta }

# ── Setup: backend ────────────────────────────────────────────────────────────
$venv   = "$Root\backend\.venv"
$pip    = "$venv\Scripts\pip.exe"
$python = "$venv\Scripts\python.exe"

if (-not (Test-Path $venv)) {
    Warn "[SETUP] Creating Python virtual environment..."
    python -m venv $venv
}

$torchOk = & $python -c "import torch" 2>&1
if ($LASTEXITCODE -ne 0) {
    Warn "[SETUP] Installing PyTorch CPU-only (~200 MB, one-time)..."
    & $pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
}

Warn "[SETUP] Checking backend dependencies..."
& $pip install -r "$Root\backend\requirements.txt" -q

if (-not (Test-Path "$Root\backend\.env")) {
    Copy-Item "$Root\.env.example" "$Root\backend\.env"
    Warn "[SETUP] Created backend/.env from .env.example"
}

# ── Setup: frontend ───────────────────────────────────────────────────────────
if (-not (Test-Path "$Root\frontend\node_modules")) {
    Warn "[SETUP] Installing npm packages..."
    Push-Location "$Root\frontend"
    npm install
    Pop-Location
}

# ── Launch ────────────────────────────────────────────────────────────────────
Info ""
Info "  Backend  →  http://localhost:8000"
Info "  Frontend →  http://localhost:5173"
Info "  Ctrl+C to stop both servers."
Info ""

$uvicorn = "$venv\Scripts\uvicorn.exe"

$backendJob = Start-Job -Name "Backend" -ScriptBlock {
    Set-Location $using:Root\backend
    & $using:uvicorn app:app --reload --host 0.0.0.0 --port 8000 2>&1
}

$frontendJob = Start-Job -Name "Frontend" -ScriptBlock {
    Set-Location $using:Root\frontend
    npm run dev 2>&1
}

# ── Stream output ─────────────────────────────────────────────────────────────
try {
    while ($true) {
        foreach ($line in (Receive-Job $backendJob)) {
            BE $line
        }
        foreach ($line in (Receive-Job $frontendJob)) {
            FE $line
        }

        # Exit the loop if both jobs have died unexpectedly
        if (($backendJob.State -eq 'Failed') -or ($frontendJob.State -eq 'Failed')) {
            $failed = if ($backendJob.State -eq 'Failed') { "Backend" } else { "Frontend" }
            Warn "[$failed] process exited unexpectedly. Check output above."
            break
        }

        Start-Sleep -Milliseconds 150
    }
}
finally {
    Warn "`n[INFO] Stopping servers..."
    Stop-Job  $backendJob,  $frontendJob  -ErrorAction SilentlyContinue
    Remove-Job $backendJob, $frontendJob  -ErrorAction SilentlyContinue
    Ok "[INFO] Both servers stopped."
}
