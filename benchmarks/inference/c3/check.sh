#!/usr/bin/env bash
# Only the parent reads the original GGUF. Each invocation starts fresh ranks.
set -euo pipefail
cd "$(dirname "$0")/../../.."
model=${1:?usage: check.sh MODEL.gguf}
cargo build --locked -p infer-model-manager --example c3
binary="${CARGO_TARGET_DIR:-target}/debug/examples/c3"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
check() {
    local cache="$tmp/$1"
    shift
    local cold warm
    cold=$("$binary" "$model" "$cache" "$@")
    echo "$cold"
    grep -Eq '^total_transferred=[1-9][0-9]*$' <<< "$cold"
    cp "$cache/manifest.pb" "$tmp/previous"
    warm=$("$binary" "$model" "$cache" "$@")
    cmp "$cache/manifest.pb" "$tmp/previous"
    grep -qx 'total_transferred=0' <<< "$warm"
    echo 'warm=0'
}
check pair 700000 500000
check trio 800000:1 500000:2 500000:3
check four 600000 400000 400000 400000
if "$binary" "$model" "$tmp/small" 300000 500000 >"$tmp/log" 2>&1; then exit 1; fi
grep -q 'no feasible aligned placement' "$tmp/log"
files=("$tmp/pair/rank-1/"*)
printf 'bad' > "${files[0]}"
if "$binary" "$model" "$tmp/pair" 700000 500000 >"$tmp/log" 2>&1; then exit 1; fi
grep -q 'bad shard' "$tmp/log"
echo 'budget and corrupt cache rejected'
