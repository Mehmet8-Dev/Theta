#!/usr/bin/env bash
# Reuse the pinned model and independent oracle prepared by check.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=${1:?usage: compare.sh SCRATCH BACKEND...}
shift
test "$#" -gt 0
cargo build --locked --release -p infer-inference --example c1
binary="${CARGO_TARGET_DIR:-target}/release/examples/c1"
for sequence in "1" "1 260 300 400" "1 511 42 259 3 4 5 6"; do
    read -ra ids <<< "$sequence"
    "$work/oracle" "$work/model.gguf" "${ids[@]}" > "$work/logits.txt" 2>"$work/oracle.log"
    for backend in "$@"; do
        THETA_BACKEND="$backend" THETA_SAMPLES="${THETA_SAMPLES:-100}" \
            "$binary" "$work/model.gguf" "$work/logits.txt" "${ids[@]}"
    done
done
