#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
state="$HOME/Library/Application Support/Theta"
mkdir -p "$state"
if [[ ! -f "$state/worker.pem" ]]; then
    ./infer-cli pair "${1:-$HOME/Downloads/theta.invite.json}" "$state/worker.pem"
fi
read -rp "C2 IP (örnek 192.168.1.20): " address
exec ./worker-daemon "$address:18444" "$state/worker.pem"
