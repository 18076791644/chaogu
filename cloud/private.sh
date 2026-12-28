#!/bin/sh
# Optional Tailscale userspace proxy. Never enable Funnel.
set -eu
umask 077
cd "$HOME/tiger/private"
sock="$PWD/ts.sock"
if ! ./tailscale --socket="$sock" status --json >status.tmp 2>/dev/null; then
    (
        flock -n 8 || exit 0
        exec ./tailscaled --tun=userspace-networking --state="$PWD/ts.state" --socket="$sock" --no-logs-no-support >daemon.log 2>&1
    ) 8>daemon.lock </dev/null >/dev/null 2>&1 &
    sleep 3
    ./tailscale --socket="$sock" status --json >status.tmp
fi
if python3 -c 'import json;exit(json.load(open("status.tmp"))["BackendState"]!="Running")'; then
    if ! ./tailscale --socket="$sock" serve status --json | grep -q '127.0.0.1:8787'; then
        ./tailscale --socket="$sock" serve --bg --http=80 http://127.0.0.1:8787 >serve.log 2>&1
    fi
fi
