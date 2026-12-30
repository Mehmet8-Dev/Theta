#!/usr/bin/env bash
# Build a native model stage and optional local Core ML execution helper together.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Apple Silicon macOS required" >&2; exit 1; }
export SDKROOT="${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}"
[[ -f "$SDKROOT/usr/include/infiniband/verbs.h" ]] || {
    echo "Select a macOS SDK with Apple Thunderbolt Verbs headers via SDKROOT or xcode-select" >&2
    exit 1
}
cargo build --release --locked -p infer-inference --example stage
target_dir="${CARGO_TARGET_DIR:-target}/release/examples"
xcrun swiftc -sdk "$SDKROOT" -O -parse-as-library -target arm64-apple-macos15.0 \
    infrastructure/desktop/ThetaANE.swift -o "$target_dir/theta-ane"
xcrun --sdk macosx clang -isysroot "$SDKROOT" -arch arm64 -mmacosx-version-min=15.0 -O2 \
    -fobjc-arc -fblocks -framework Foundation -framework Metal \
    infrastructure/desktop/ThetaMetal4.m -o "$target_dir/theta-metal4"
"$target_dir/stage" identity cpu | python3 -c \
    'import json,sys; sys.exit(0 if json.load(sys.stdin)["thunderbolt_compiled"] else 1)'
