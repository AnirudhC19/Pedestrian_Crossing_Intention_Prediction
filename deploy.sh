#!/usr/bin/env bash
# =============================================================================
# Automated Production Deployment Script for Linux & macOS
# Pedestrian Crossing Intention Prediction & ADAS Safety System
# =============================================================================

set -e

PORT=${PORT:-8000}
HOST=${HOST:-"0.0.0.0"}
SSL=${SSL:-0}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================="
echo " Pedestrian Crossing Intention Prediction - Production Deployer"
echo "================================================================="

# Check mode arguments
MODE="local"
for arg in "$@"; do
    case $arg in
        --docker)
            MODE="docker"
            ;;
        --ssl)
            SSL=1
            ;;
        --systemd)
            MODE="systemd"
            ;;
        --check)
            MODE="check"
            ;;
        --port=*)
            PORT="${arg#*=}"
            ;;
    esac
done

if [ "$MODE" = "docker" ]; then
    echo "[*] Deploying via Docker Compose..."
    if ! command -v docker &> /dev/null; then
        echo "[-] Docker is not installed. Please install Docker and docker-compose."
        exit 1
    fi
    docker compose down 2>/dev/null || true
    docker compose up --build -d
    echo "[+] Container deployed successfully!"
    echo "    URL: http://127.0.0.1:8000"
    docker compose ps
    exit 0
fi

if [ "$MODE" = "systemd" ]; then
    echo "[*] Installing systemd service..."
    if [ "$EUID" -ne 0 ]; then
        echo "[-] Please run with sudo to install systemd service: sudo ./deploy.sh --systemd"
        exit 1
    fi
    cp "$SCRIPT_DIR/pedestrian-prediction.service" /etc/systemd/system/
    systemctl daemon-reload
    systemctl enable pedestrian-prediction.service
    systemctl restart pedestrian-prediction.service
    echo "[+] Service installed and started!"
    systemctl status pedestrian-prediction.service --no-pager
    exit 0
fi

# Local Virtual Environment Setup
VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "[*] Creating Python virtual environment in .venv..."
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install -r requirements.txt
    "$VENV_DIR/bin/pip" install cryptography
fi

PYTHON_BIN="$VENV_DIR/bin/python"

# SSL Certificate Check
if [ "$SSL" -eq 1 ]; then
    if [ ! -f "cert.pem" ] || [ ! -f "key.pem" ]; then
        echo "[*] Generating self-signed TLS certificates for HTTPS..."
        "$PYTHON_BIN" generate_ssl_certs.py
    fi
fi

# Run Build Smoke Test
echo "[*] Running Pre-Deployment Build Verification..."
"$PYTHON_BIN" verify_build.py
if [ $? -ne 0 ]; then
    echo "[-] Verification failed. Aborting deployment."
    exit 1
fi
echo "[+] Verification PASSED!"

if [ "$MODE" = "check" ]; then
    exit 0
fi

# Launch Server
PROTO="http"
ARGS=("-u" "dashboard.py" "--port" "$PORT" "--host" "$HOST")
if [ "$SSL" -eq 1 ]; then
    ARGS+=("--ssl")
    PROTO="https"
fi

echo "================================================================="
echo " Starting production server on $PROTO://$HOST:$PORT"
echo " Press Ctrl+C to terminate."
echo "================================================================="
exec "$PYTHON_BIN" "${ARGS[@]}"
