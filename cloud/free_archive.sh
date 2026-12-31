#!/bin/sh
set -eu
cd "$HOME/tiger"
export PYTHONPATH="$PWD/src:$PWD/cloud:$PWD/lib:$PWD/deps" TZ=Asia/Shanghai
unset DATAAPI_TOKEN
day=$(date +%Y%m%d)
echo "archive attempt $(date -Is)"
if [ ! -f "data/cloud/free/$day.parquet" ]; then
  python3 -c 'from free_mode import previous; import sys; sys.exit(0 if previous(sys.argv[1])[1] else 1)' "$day" || { echo "closed or unknown calendar"; exit 0; }
fi
timeout 600 python3 -u cloud/sector.py data/cloud/free_archive/industry cloud/archive_sector_seed.parquet || echo "sector unavailable"
nice -n 10 python3 -u cloud/free_archive.py
