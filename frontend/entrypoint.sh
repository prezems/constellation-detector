#!/bin/sh
port="${PORT_HOSTA:-8080}"
if [ -n "$LAN_ADRESY" ]; then
  echo "$LAN_ADRESY" | tr ',' '\n' | while read -r address; do
    if [ -n "$address" ]; then
      echo "Adres w sieci lokalnej: http://${address}:${port}"
    fi
  done
else
  echo "Skrypt uruchomienia nie podał adresów LAN. Port na komputerze: ${port}"
fi
exec nginx -g "daemon off;"
