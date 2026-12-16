<#
.SYNOPSIS
  Automated Production Deployment Script for Windows
  Pedestrian Crossing Intention Prediction & ADAS Safety System

.DESCRIPTION
  Deploys and launches the pedestrian crossing intention prediction server.
  Validates Python environment, dependencies, models, and SSL certificates.
  Supports both interactive foreground execution and background daemon service.

.PARAMETER Port
  The HTTP/HTTPS port to bind (default: 8000).

.PARAMETER SSL
  Enable HTTPS/TLS mode (auto-generates self-signed certificates if missing).

.PARAMETER Background
  Run as a background daemon process.

.PARAMETER CheckOnly
  Run build verification smoke test and exit without starting server.
#>

param(
    [int]$Port = 8000,
    [switch]$SSL,
    [switch]$Background,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $ScriptDir

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " Pedestrian Crossing Intention Prediction - Production Deployer" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

# 1. Locate Python executable in .venv or system
$PythonPath = Join-Path $ScriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonPath)) {
    Write-Host "[!] Virtual environment (.venv) not found at: $PythonPath" -ForegroundColor Yellow
    $SystemPython = (Get-Command python -ErrorAction SilentlyContinue).Source
    if ($SystemPython) {
        Write-Host "[*] Found system python: $SystemPython" -ForegroundColor Green
        $PythonPath = $SystemPython
    } else {
        Write-Host "[-] Python is not installed or not in PATH. Please install Python 3.10." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "[+] Using project virtual environment: $PythonPath" -ForegroundColor Green
}

# 2. Verify Python version
$PyVer = & $PythonPath -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "[+] Python runtime version: $PyVer" -ForegroundColor Green

# 3. Handle SSL Certificates
if ($SSL) {
    $CertFile = Join-Path $ScriptDir "cert.pem"
    $KeyFile = Join-Path $ScriptDir "key.pem"
    if ((-not (Test-Path $CertFile)) -or (-not (Test-Path $KeyFile))) {
        Write-Host "[*] SSL requested but certificates missing. Generating self-signed TLS certificates..." -ForegroundColor Yellow
        & $PythonPath (Join-Path $ScriptDir "generate_ssl_certs.py")
    } else {
        Write-Host "[+] SSL certificates detected: $CertFile" -ForegroundColor Green
    }
}

# 4. Run Build & Model Smoke Test Verification
Write-Host "`n[*] Running Pre-Deployment Build Verification..." -ForegroundColor Cyan
$VerifyScript = Join-Path $ScriptDir "verify_build.py"
& $PythonPath $VerifyScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "[-] Pre-deployment verification failed! Aborting deployment." -ForegroundColor Red
    exit 1
}
Write-Host "[+] Pre-deployment verification PASSED!`n" -ForegroundColor Green

if ($CheckOnly) {
    Write-Host "[*] CheckOnly mode specified. Exiting with success." -ForegroundColor Green
    exit 0
}

# 5. Check if Port is Already in Use
$ExistingConn = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' }
if ($ExistingConn) {
    $ConflictingPid = $ExistingConn.OwningProcess | Select-Object -First 1
    Write-Host "[!] Port $Port is currently occupied by PID: $ConflictingPid" -ForegroundColor Yellow
    $Proc = Get-Process -Id $ConflictingPid -ErrorAction SilentlyContinue
    if ($Proc -and ($Proc.ProcessName -match "python")) {
        Write-Host "[*] Terminating existing instance (PID $ConflictingPid)..." -ForegroundColor Yellow
        Stop-Process -Id $ConflictingPid -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    } else {
        Write-Host "[-] Port $Port is used by non-Python process: $($Proc.ProcessName). Please use a different port via -Port <number>." -ForegroundColor Red
        exit 1
    }
}

# 6. Launch Server
$Proto = if ($SSL) { "https" } else { "http" }
$DashboardScript = Join-Path $ScriptDir "dashboard.py"
$ArgsList = @("-u", $DashboardScript, "--port", "$Port")
if ($SSL) {
    $ArgsList += "--ssl"
}

if ($Background) {
    Write-Host "[*] Launching server in background daemon mode..." -ForegroundColor Cyan
    $LogPath = Join-Path $ScriptDir "server.log"
    $PidPath = Join-Path $ScriptDir "server.pid"

    $Process = Start-Process -FilePath $PythonPath -ArgumentList $ArgsList -RedirectStandardOutput $LogPath -RedirectStandardError $LogPath -PassThru -WindowStyle Hidden
    $Process.Id | Out-File -FilePath $PidPath -Encoding ascii

    Start-Sleep -Seconds 3
    if ($Process.HasExited) {
        Write-Host "[-] Server failed to start! Check logs at: $LogPath" -ForegroundColor Red
        Get-Content $LogPath -Tail 20
        exit 1
    }

    Write-Host "=================================================================" -ForegroundColor Green
    Write-Host " Deployment Successful! Service is running in the background." -ForegroundColor Green
    Write-Host " PID:              $($Process.Id) (Saved to: $PidPath)" -ForegroundColor Green
    Write-Host " Local URL:        ${Proto}://127.0.0.1:${Port}" -ForegroundColor Green
    Write-Host " Log File:         $LogPath" -ForegroundColor Green
    Write-Host " Stop Command:     Stop-Process -Id $($Process.Id) -Force" -ForegroundColor Green
    Write-Host "=================================================================" -ForegroundColor Green
} else {
    Write-Host "[*] Starting server in active console mode on ${Proto}://127.0.0.1:${Port}..." -ForegroundColor Cyan
    Write-Host "Press Ctrl+C to stop the server.`n" -ForegroundColor DarkGray
    & $PythonPath $ArgsList
}
