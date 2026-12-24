#!/usr/bin/env bash
# Reuse the pinned model and Theta CPU reference prepared by check.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=${1:?usage: compare.sh SCRATCH BACKEND...}
shift
test "$#" -gt 0
cargo build --locked --release -p infer-inference --example c1
binary="${CARGO_TARGET_DIR:-target}/release/examples/c1"
for sequence in "1" "1 260 300 400" "1 511 42 259 3 4 5 6"; do
    read -ra ids <<< "$sequence"
    if (( ${#ids[@]} == 8 )); then
        cp benchmarks/inference/c1/logits-8.txt "$work/logits.txt"
    else
        "$binary" "$work/model.gguf" --cpu-reference "${ids[@]}" > "$work/logits.txt"
    fi
    for backend in "$@"; do
        THETA_BACKEND="$backend" THETA_SAMPLES="${THETA_SAMPLES:-100}" \
            "$binary" "$work/model.gguf" "$work/logits.txt" "${ids[@]}"
    done
done
