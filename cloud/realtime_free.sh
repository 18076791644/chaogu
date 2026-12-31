#!/bin/sh
set -eu
cd "$HOME/tiger"
export PYTHONPATH="$PWD/src:$PWD/cloud:$PWD/lib:$PWD/deps" TZ=Asia/Shanghai
unset DATAAPI_TOKEN
exec python3 -u cloud/realtime_free.py "$@"
