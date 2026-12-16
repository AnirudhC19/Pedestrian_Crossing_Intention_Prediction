# 🚀 Production Deployment Guide: Pedestrian Crossing Intention Prediction

This guide provides end-to-end instructions for deploying the **Pedestrian Crossing Intention Prediction & ADAS Safety System** across all environments: local Windows/macOS workstations, Linux cloud instances (AWS EC2, GCP, Azure), Docker containers, and production reverse proxies.

---

## 📋 Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [One-Click Windows Deployment](#1-one-click-windows-deployment)
3. [Containerized Deployment (Docker & Compose)](#2-containerized-deployment-docker--compose)
4. [Linux Server & Cloud VPS Deployment (systemd)](#3-linux-server--cloud-vps-deployment-systemd)
5. [Enabling HTTPS for Mobile & Multi-Device Camera Access](#4-enabling-https-for-mobile--multi-device-camera-access)
6. [Nginx Reverse Proxy & SSL Termination](#5-nginx-reverse-proxy--ssl-termination)
7. [Cloud Platforms (AWS, GCP, Railway, Render, Hugging Face)](#6-cloud-platforms)
8. [Production Health Checks & REST API Endpoints](#7-production-health-checks--rest-api-endpoints)

---

## Architecture Overview

```
                      ┌───────────────────────────────────────────┐
                      │    Client Browser / Mobile / In-Car HUD   │
                      └─────────────────────┬─────────────────────┘
                                            │ HTTP/HTTPS / REST / MJPEG
                                            ▼
                      ┌───────────────────────────────────────────┐
                      │    Nginx Reverse Proxy / SSL Terminator   │ (Optional)
                      └─────────────────────┬─────────────────────┘
                                            │ Reverse Proxy (Port 8000)
                                            ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│               ThreadingHTTPServer (`dashboard.py` Production Daemon)            │
├─────────────────────────────────────────────────────────────────────────────────┤
│  ⚡ REST APIs:           /api/predict  |  /api/distance  |  /api/health          │
│  📊 Dataset Endpoints:   /api/datasets |  /api/benchmark                         │
│  📷 Live Camera Engine:  16 FPS Stream | Optical Flow Motion | 10m ADAS Envelope│
│  🚗 Multi-View Hub:      360° Omnidirectional Crossover | Front | Left | Right  │
│  🧠 Deep Learning:       MASK_PCPA_4_2D (SOTA) | MobileNet-SSD | DistanceNet     │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. One-Click Windows Deployment

The repository includes `deploy.ps1`, an automated deployment script for Windows environments.

### Standard Foreground Launch (HTTP Port 8000)
```powershell
.\deploy.ps1
```

### Background Daemon Deployment
Runs the server as a persistent background process with output logged to `server.log`:
```powershell
.\deploy.ps1 -Background
```
*To stop the background service:*
```powershell
Stop-Process -Id (Get-Content server.pid) -Force
```

### Secure HTTPS Deployment (for Remote Phone / Tablet Cameras)
Auto-generates self-signed TLS certificates (`cert.pem`, `key.pem`) and enables secure HTTPS:
```powershell
.\deploy.ps1 -SSL -Port 8443
```

### Build Smoke Test Verification Only
```powershell
.\deploy.ps1 -CheckOnly
```

---

## 2. Containerized Deployment (Docker & Compose)

Containerization guarantees identical execution across any operating system without worrying about system libraries or Python version mismatches.

### Quick Start with Docker Compose
```bash
# Build and start container in the background
docker compose up --build -d

# Check running status and health
docker compose ps

# View live container logs
docker compose logs -f

# Stop the container
docker compose down
```

### Running with Docker CLI Directly
```bash
# 1. Build Docker image
docker build -t pedestrian-intention-app:latest .

# 2. Run container
docker run -d \
  --name pedestrian_service \
  --restart unless-stopped \
  -p 8000:8000 \
  pedestrian-intention-app:latest

# 3. Test container health
curl -f http://localhost:8000/api/health
```

---

## 3. Linux Server & Cloud VPS Deployment (systemd)

For long-term, 24/7 continuous operation on Linux (Ubuntu 20.04/22.04/24.04, Debian, RHEL, CentOS):

### Automated Installation via `deploy.sh`
```bash
chmod +x deploy.sh
./deploy.sh
```

### Setting Up as a systemd Background Service
```bash
# Install and start systemd daemon
sudo ./deploy.sh --systemd

# Check service status
sudo systemctl status pedestrian-prediction.service

# View journal logs
sudo journalctl -u pedestrian-prediction.service -f -n 50

# Restart or stop
sudo systemctl restart pedestrian-prediction.service
sudo systemctl stop pedestrian-prediction.service
```

---

## 4. Enabling HTTPS for Mobile & Multi-Device Camera Access

Modern mobile browsers (Chrome, Safari, Firefox on Android/iOS) strictly require a **secure context (HTTPS)** to allow camera access via `navigator.mediaDevices.getUserMedia`.

### Generate Self-Signed Certificates
```bash
.\.venv\Scripts\python.exe generate_ssl_certs.py
# Creates cert.pem and key.pem valid for 365 days
```

### Launch in HTTPS Mode
```bash
.\.venv\Scripts\python.exe -u dashboard.py --port 8443 --ssl
```
Access the dashboard on your phone using:
`https://<YOUR_LOCAL_IP>:8443`
*(Accept the browser self-signed security prompt once, and the live camera feed will immediately activate).*

---

## 5. Nginx Reverse Proxy & SSL Termination

For enterprise environments with high traffic or public domain names, place Nginx in front of `dashboard.py`:

```nginx
# Sample configuration excerpt from nginx.conf
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_http_version 1.1;

        # Essential for MJPEG live camera stream
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_read_timeout 86400s;
    }
}
```

---

## 6. Cloud Platforms

### AWS EC2 / Google Cloud Compute Engine
1. Launch an Ubuntu 22.04 LTS instance (t3.medium or larger recommended).
2. Open ports `80`, `443`, or `8000` in the Security Group / Firewall.
3. Clone repository and run:
   ```bash
   git clone <repo-url>
   cd Pedestrian_Crossing_Intention_Prediction-main
   sudo ./deploy.sh --systemd
   ```

### Hugging Face Spaces (Docker Space)
1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) with SDK set to **Docker**.
2. Push this repository. The provided `Dockerfile` will automatically build and serve the application on port `7860` (set `ENV PORT=7860` or `--port 7860`).

---

## 7. Production Health Checks & REST API Endpoints

Once deployed, the following endpoints are available:

| Endpoint | Method | Description | Sample Response |
| :--- | :---: | :--- | :--- |
| `/api/health` | `GET` | Container/service heartbeat check | `{"status": "ok", "service": "Pedestrian Crossing Intention Prediction Server"}` |
| `/api/predict` | `GET/POST` | Real-time multi-modal intention inference | `{"probability": 0.88, "crossing_verdict": true, "critical_alert": true}` |
| `/api/distance` | `GET/POST` | Deep Learning distance estimation (meters) | `{"distance_m": 8.4, "within_10m": true, "risk_category": "HIGH"}` |
| `/api/datasets` | `GET` | Specifications of JAAD, PIE, nuScenes, Cityscapes | Returns full dataset metadata and cache paths |
| `/api/benchmark` | `GET` | Published model benchmarks across all 4 datasets | Returns accuracy, AUC, F1, precision, recall |
| `/api/video_feed` | `GET` | Real-time multi-view MJPEG stream | Continuous HTTP multipart video stream |
