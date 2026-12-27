#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
test -s ../data/cloud/derived/pulse/current || { echo "Missing data/cloud seed"; exit 1; }
if [ ! -f .env ]; then
  printf 'SITE=\nPUSH_CONTACT=mailto:\nDATAAPI_TOKEN=\nDRAGON_KEY=%s\n' "$(openssl rand -hex 32)" > .env
  echo "Fill cloud/.env and rerun. Keep the generated key private."
  exit 0
fi
chmod 600 .env
chown -R 10001:10001 ../data/cloud
docker compose build market
docker compose up -d --no-build
docker compose ps
