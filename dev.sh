#!/usr/bin/env bash
trap 'kill 0' EXIT

NETWORK=false
for arg in "$@"; do
  if [[ "$arg" == "--network" ]]; then
    NETWORK=true
  fi
done

if $NETWORK; then
  HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  if [[ -z "$HOST_IP" ]]; then
    echo "Could not detect a LAN IP address." >&2
    exit 1
  fi

  export VITE_API_BASE_URL="http://${HOST_IP}:8000"
  export CORS_ORIGINS="http://localhost:5173,http://${HOST_IP}:5173"

  echo "Network mode — open on this machine:  http://localhost:5173"
  echo "Network mode — open on other devices: http://${HOST_IP}:5173"
  echo "API URL for frontend:               ${VITE_API_BASE_URL}"
  echo

  (cd backend && source .venv/bin/activate && python -m src.api.server) &
  (cd frontend && npm run dev -- --host) &
else
  (cd backend && source .venv/bin/activate && python -m src.api.server) &
  (cd frontend && npm run dev) &
fi

wait
