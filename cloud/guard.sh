#!/bin/sh
# Run once per minute under the ordinary deployment account.
set -eu
umask 077
cd "$HOME/tiger"
export DRAGON_HOME="$PWD/data/cloud" DRAGON_MODE=unified TZ=Asia/Shanghai
export PYTHONPATH="$PWD/src:$PWD/cloud:$PWD/lib:$PWD/deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
if [ ! -s .access ]; then
    (set -C; python3 -c 'import secrets;print(secrets.token_urlsafe(40))' > .access)
fi
for job in runner api; do
    (
        flock -n 9 || exit 0
        if [ "$job" = runner ] && [ -s private/dataapi.token ]; then
            export DATAAPI_TOKEN="$(cat private/dataapi.token)"
        fi
        if [ "$job" = api ]; then
            export DRAGON_KEY="$(cat .access)" BIND=127.0.0.1 PORT=8787
        fi
        if [ -f "logs/$job.log" ] && [ "$(wc -c < "logs/$job.log")" -gt 5000000 ]; then
            mv "logs/$job.log" "logs/$job.previous"
        fi
        exec python3 -u "cloud/$job.py" >>"logs/$job.log" 2>&1
    ) 9>"logs/$job.lock" </dev/null >/dev/null 2>&1 &
done
if [ -x private/tailscaled ]; then sh cloud/private.sh; fi
