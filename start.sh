#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo "========================================================"
echo "  TEKNOFEST 2026 SAVASAN IHA - TEK TIK KONTROL MERKEZI"
echo "========================================================"

if ! command -v docker >/dev/null 2>&1; then
  echo "[HATA] Docker bulunamadi. Lutfen Docker Engine kurun."
  exit 1
fi

if ! docker image inspect savasan-iha-sim:latest >/dev/null 2>&1 || ! docker image inspect savasan-iha-mock-server:latest >/dev/null 2>&1; then
  echo "[1/2] Ilk kurulum: Docker imajlari derleniyor..."
  docker compose -f docker/docker-compose.yml build
fi

(sleep 2 && (xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1 || true)) &

echo "[2/2] Web YKI baslatiliyor: http://127.0.0.1:8080"
if command -v uv >/dev/null 2>&1; then
  exec uv run --python 3.12 --with fastapi --with "uvicorn[standard]" --with httpx --with pymavlink --with opencv-contrib-python-headless --with numpy \
    uvicorn src.gcs.server:app --host 0.0.0.0 --port 8080
else
  exec python3 -m uvicorn src.gcs.server:app --host 0.0.0.0 --port 8080
fi
