<#
.SYNOPSIS
    One-step launcher. Double-click RUN_ME.bat in the repository root.

.DESCRIPTION
    Checks the machine has what it needs, sets up a virtual environment,
    installs the Python packages, starts the server and opens the browser.

    Node is deliberately not required. The backend serves the built React app
    itself (see FRONTEND_DIST in backend/config.py), so everything runs on one
    port and there is no second process to manage.

    Every failure below exits with a message saying what to do about it. The
    goal is that nothing here ever prints a stack trace at someone who only
    wants to look at the app.
#>

param(
    # The port was hard-coded here while README's troubleshooting told the reader to
    # change PORT in backend/.env. Nothing reads settings.PORT -- the container takes
    # PORT from the environment in its CMD, and this script used its own literal -- so
    # that instruction moved nothing. Both now work: -Port on the command line, or the
    # PORT environment variable.
    [int]$Port = $(if ($env:PORT) { [int]$env:PORT } else { 8000 })
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Url = "http://localhost:$Port"

function Step ($msg) { Write-Host "  $msg" -ForegroundColor Cyan }
function Ok   ($msg) { Write-Host "  $msg" -ForegroundColor Green }
function Warn ($msg) { Write-Host "  $msg" -ForegroundColor Yellow }

function Fail ($title, $what) {
    Write-Host ""
    Write-Host "  ---------------------------------------------------------" -ForegroundColor Red
    Write-Host "   CANNOT START: $title" -ForegroundColor Red
    Write-Host "  ---------------------------------------------------------" -ForegroundColor Red
    Write-Host ""
    foreach ($line in $what) { Write-Host "   $line" }
    Write-Host ""
    exit 1
}

Write-Host ""
Write-Host "  Multi-Stage Image Retrieval" -ForegroundColor White
Write-Host "  ========================" -ForegroundColor White
Write-Host ""

# ---------------------------------------------------------------------------
# 1. Python
# ---------------------------------------------------------------------------
# Prefer the py launcher: on Windows a bare `python` is often the Microsoft
# Store stub, which exists, runs, and does nothing useful.

$pythonExe = $null
foreach ($candidate in @(@('py', '-3'), @('python'))) {
    $exe = $candidate[0]
    $prefix = @()
    if ($candidate.Count -gt 1) { $prefix = $candidate[1..($candidate.Count - 1)] }
    try {
        $version = & $exe @prefix -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version) {
            $parts = $version.Trim().Split('.')
            if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10) {
                $pythonExe = $exe
                $pythonArgs = $prefix
                Ok "Python $($version.Trim()) found."
                break
            }
            else {
                Warn "Found Python $($version.Trim()), but 3.10 or newer is required."
            }
        }
    }
    catch { }
}

if (-not $pythonExe) {
    Fail "Python 3.10 or newer was not found" @(
        "Install Python from https://www.python.org/downloads/",
        "",
        "IMPORTANT: tick 'Add python.exe to PATH' on the first screen of the",
        "installer. Then close this window, open a new one, and run this file",
        "again."
    )
}

# ---------------------------------------------------------------------------
# 2. The search index
# ---------------------------------------------------------------------------
# Checked before anything is installed, because a missing index is the one
# failure that produces no error at all: the server starts, the page loads,
# and every search silently returns nothing.

$dbFile = Join-Path $Root "data\chroma_db\chroma.sqlite3"
if (-not (Test-Path $dbFile)) {
    Fail "the search index is missing" @(
        "Expected: data\chroma_db\chroma.sqlite3",
        "",
        "The app will run without it, but every search returns no results and",
        "nothing reports an error, so it is treated as a hard failure here.",
        "",
        "Ask for the index archive and unzip it into the data\ folder, so you",
        "end up with data\chroma_db\ and data\thumbnails\.",
        "See the 'Get an index first' section of README.md."
    )
}

$thumbs = Join-Path $Root "data\thumbnails"
if (Test-Path $thumbs) {
    $thumbCount = @(Get-ChildItem $thumbs -Filter *.jpg -ErrorAction SilentlyContinue).Count
    if ($thumbCount -eq 0) {
        Warn "data\thumbnails\ is empty - results will load but show broken images."
    }
    else {
        Ok "Index and $thumbCount thumbnails found."
    }
}
else {
    Warn "data\thumbnails\ is missing - results will load but show broken images."
}

# ---------------------------------------------------------------------------
# 3. Port
# ---------------------------------------------------------------------------

$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Fail "port $Port is already in use" @(
        "Something else is listening on port $Port - usually a backend left",
        "running from an earlier session.",
        "",
        "Close it, or run this in PowerShell to stop it:",
        "    Stop-Process -Id $($busy[0].OwningProcess)"
    )
}

# ---------------------------------------------------------------------------
# 4. Virtual environment and packages
# ---------------------------------------------------------------------------

$venv = Join-Path $Root "backend\.venv"

# Ask an interpreter whether it can import something, without that question being
# able to kill the script.
#
# $ErrorActionPreference is 'Stop' at the top of this file, and in Windows
# PowerShell redirecting a native command's stderr turns each line into a
# NativeCommandError -- which under 'Stop' is terminating. So
#
#     & $venvPython -c "import torch" 2>$null | Out-Null
#
# aborted the whole launcher with a raw traceback the moment torch was absent,
# which is every first run: exactly the case the next fifteen lines exist to
# handle. Reproduced 2026-09-07 and fixed here.
function Test-CanImport ($exe, $module) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe -c "import $module" 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    }
    catch { return $false }
    finally { $ErrorActionPreference = $previous }
}
$venvPython = Join-Path $venv "Scripts\python.exe"
$uvicorn = Join-Path $venv "Scripts\uvicorn.exe"

if (-not (Test-Path $venvPython)) {
    Step "Creating the virtual environment (one time)..."
    & $pythonExe @pythonArgs -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        Fail "the virtual environment could not be created" @(
            "Running this by hand may show a clearer reason:",
            "    $pythonExe $($pythonArgs -join ' ') -m venv backend\.venv"
        )
    }
}

# torch has to be installed from the CPU index BEFORE the requirements file.
# The CLIP package depends on torch, and without this index pip resolves the
# CUDA build instead - multiple gigabytes of GPU libraries on a machine that
# will never use them.
if (-not (Test-CanImport $venvPython 'torch')) {
    Step "Installing PyTorch, CPU build (one time, about 200 MB)..."
    Warn "This is the slow part. Several minutes on a normal connection."
    & $venvPython -m pip install --disable-pip-version-check -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) {
        Fail "PyTorch could not be installed" @(
            "This is almost always the network. Check the connection and run",
            "this file again - anything already downloaded is kept."
        )
    }
}

Step "Checking the remaining packages..."
& $venvPython -m pip install --disable-pip-version-check -q -r (Join-Path $Root "backend\requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Fail "the Python packages could not be installed" @(
        "Run this by hand to see which package failed:",
        "    backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt"
    )
}
Ok "Packages ready."

# ---------------------------------------------------------------------------
# 5. Settings and the built frontend
# ---------------------------------------------------------------------------

$envFile = Join-Path $Root "backend\.env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $Root ".env.example") $envFile
    Ok "Created backend\.env from .env.example."
}

# The backend mounts this folder at "/" when it exists, which is what makes the
# single-port, no-Node setup work. It is committed, so this should always pass;
# the fallback only matters for a working copy that has cleaned it away.
$distIndex = Join-Path $Root "frontend\dist\index.html"
if (-not (Test-Path $distIndex)) {
    Warn "frontend\dist is missing, so only the API will be served."
    Warn "Rebuild it with: cd frontend; npm install; npm run build"
}

# ---------------------------------------------------------------------------
# 6. Start, wait, open the browser
# ---------------------------------------------------------------------------

Write-Host ""
Step "Starting the server..."
Warn "The first start downloads two models: CLIP ViT-B/32 (338 MB) for text"
Warn "search, and DINOv2 (330 MB) for image search and its saliency maps."
Warn "About 670 MB in total. It has not frozen - it just takes a few minutes"
Warn "the first time only."
Write-Host ""

$server = Start-Process -FilePath $uvicorn `
    -ArgumentList "app:app", "--host", "127.0.0.1", "--port", "$Port" `
    -WorkingDirectory (Join-Path $Root "backend") `
    -NoNewWindow -PassThru

# Poll until the API answers. 10 minutes is generous on purpose: the ceiling
# here is a first-run model download on a slow connection, not the server.
$deadline = (Get-Date).AddMinutes(10)
$health = $null
while ((Get-Date) -lt $deadline) {
    if ($server.HasExited) {
        Fail "the server stopped while starting up" @(
            "It exited with code $($server.ExitCode). The messages above this",
            "line say why."
        )
    }
    try { $health = Invoke-RestMethod "$Url/api/health" -TimeoutSec 3 } catch { }
    if ($health) { break }
    Start-Sleep -Seconds 2
}

if (-not $health) {
    try { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue } catch { }
    Fail "the server did not become ready in 10 minutes" @(
        "The messages above may say why. A very slow first-time model download",
        "is the usual innocent cause - running this file again will resume it."
    )
}

if ($health.indexed_images -eq 0) {
    try { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue } catch { }
    Fail "the server started but the index is empty" @(
        "/api/health reports 0 indexed images, so every search would return",
        "nothing while appearing to work. See 'Get an index first' in README.md."
    )
}

Write-Host ""
Ok "Ready. $($health.indexed_images) images indexed."
Write-Host ""
Write-Host "  Open in your browser:  $Url" -ForegroundColor White
Write-Host ""
Write-Host "  Try:  a red double decker bus" -ForegroundColor Gray
Write-Host "        a plate of pizza on a table" -ForegroundColor Gray
Write-Host "        then click a result to see the heatmap" -ForegroundColor Gray
Write-Host ""
Write-Host "  Close this window, or press Ctrl+C, to stop the server." -ForegroundColor Yellow
Write-Host ""

Start-Process $Url

# Hold the window open while the server runs, and stop the server on the way
# out. Without the finally block, closing this window would orphan uvicorn and
# port 8000 would still be taken on the next run.
try {
    Wait-Process -Id $server.Id
}
finally {
    Write-Host ""
    Step "Stopping the server..."
    try { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue } catch { }
    Ok "Stopped."
}
