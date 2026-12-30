#!/usr/bin/env bash
# Build a native model stage and optional local Core ML execution helper together.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Apple Silicon macOS required" >&2; exit 1; }
cargo build --release --locked -p infer-inference --example stage
target_dir="${CARGO_TARGET_DIR:-target}/release/examples"
xcrun swiftc -O -parse-as-library -target arm64-apple-macos15.0 \
    infrastructure/desktop/ThetaANE.swift -o "$target_dir/theta-ane"
