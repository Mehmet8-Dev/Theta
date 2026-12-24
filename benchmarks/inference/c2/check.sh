#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=${1:?usage: check.sh SCRATCH [BACKEND...]}
shift
mkdir -p "$work"
work=$(realpath "$work")
THETA_BACKEND=cpu benchmarks/inference/c1/check.sh "$work"
export THETA_MODEL="$work/model.gguf" THETA_ORACLE="$work/oracle"
for backend in cpu "$@"; do
    THETA_BACKEND="$backend" cargo test --release --locked -p infer-inference \
        reference_and_request_lifecycle -- --ignored --nocapture
done
