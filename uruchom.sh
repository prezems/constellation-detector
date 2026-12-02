#!/bin/sh
set -eu
cd "$(dirname "$0")"
port="${PORT_HOSTA:-8080}"
addresses="$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | grep -v '^169\.254\.' || true)"
export PORT_HOSTA="$port"
export LAN_ADRESY="$(printf '%s' "$addresses" | paste -sd, -)"
if [ -z "$LAN_ADRESY" ]; then
  echo "Nie znaleziono adresu IPv4 poza pętlą zwrotną."
else
  printf '%s\n' "$addresses" | while read -r address; do
    [ -n "$address" ] && echo "Adres w sieci lokalnej: http://${address}:${port}"
  done
fi
if command -v docker >/dev/null 2>&1; then
  exec docker compose up --build
fi
echo "Docker nie jest w PATH. Ta ścieżka startu wymaga Docker Compose."
exit 1
