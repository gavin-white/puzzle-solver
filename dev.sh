#!/usr/bin/env bash
# Run the frontend (Vite) and backend (Docker, same image as Cloud Run) locally.
# Usage: ./dev.sh [--network]   --network exposes both servers on the LAN.

IMAGE=puzzle-solver-backend:dev
CONTAINER=puzzle-backend-dev

cleanup() {
  docker stop "$CONTAINER" >/dev/null 2>&1
  kill 0
}
trap cleanup EXIT

NETWORK=false
for arg in "$@"; do
  if [[ "$arg" == "--network" ]]; then
    NETWORK=true
  fi
done

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not running (try: systemctl --user start docker-desktop)" >&2
  exit 1
fi

BACKEND_ENV=(-e ENVIRONMENT=development)
if [[ -f backend/.env ]]; then
  BACKEND_ENV=(--env-file backend/.env "${BACKEND_ENV[@]}")
fi
FRONTEND_ARGS=()

if $NETWORK; then
  HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  if [[ -z "$HOST_IP" ]]; then
    echo "Could not detect a LAN IP address." >&2
    exit 1
  fi

  export VITE_API_BASE_URL="http://${HOST_IP}:8000"
  BACKEND_ENV+=(-e CORS_ORIGINS="http://localhost:5173,http://${HOST_IP}:5173")
  FRONTEND_ARGS=(-- --host)

  echo "Network mode — open on this machine:  http://localhost:5173"
  echo "Network mode — open on other devices: http://${HOST_IP}:5173"
  echo "API URL for frontend:               ${VITE_API_BASE_URL}"
  echo
fi

echo "Building backend image (cached after the first run)..."
docker build -t "$IMAGE" backend || exit 1

# src/ is mounted so --reload picks up code changes without a rebuild.
docker run --rm --name "$CONTAINER" \
  -p 8000:8000 \
  "${BACKEND_ENV[@]}" \
  -v "$PWD/backend/src:/app/src:ro" \
  "$IMAGE" \
  uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload &

(cd frontend && npm run dev "${FRONTEND_ARGS[@]}") &

wait
