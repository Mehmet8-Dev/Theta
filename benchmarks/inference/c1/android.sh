#!/usr/bin/env bash
# Run against exactly one authorized ADB target. No app installation needed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=${1:?usage: android.sh SCRATCH ADB_SERIAL}
serial=${2:?select an ADB device by serial}
binary="${CARGO_TARGET_DIR:-target}/debug/examples/c1"
test -x "$binary"
echo "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d  $work/model.gguf" | sha256sum -c -
export NDK="${NDK:-${ANDROID_HOME:?Set ANDROID_HOME or NDK}/ndk/27.3.13750724}"
bin="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
export CC_aarch64_linux_android="$bin/aarch64-linux-android24-clang"
export AR_aarch64_linux_android="$bin/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
cargo build --locked --target aarch64-linux-android --release -p infer-inference --example c1
device() { adb -s "$serial" "$@"; }
test "$(device shell getprop ro.product.cpu.abi | tr -d '\r')" = arm64-v8a
remote="/data/local/tmp/theta-c1-$(openssl rand -hex 10)"
device shell mkdir -m 700 "$remote"
trap 'device shell rm -rf "$remote"' EXIT
device push "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/release/examples/c1" "$work/model.gguf" "$remote/"
device shell chmod 700 "$remote/c1"
for sequence in "1" "1 260 300 400" "1 511 42 259 3 4 5 6"; do
    read -ra ids <<< "$sequence"
    if (( ${#ids[@]} == 8 )); then
        cp benchmarks/inference/c1/logits-8.txt "$work/logits.txt"
    else
        "$binary" "$work/model.gguf" --cpu-reference "${ids[@]}" > "$work/logits.txt"
    fi
    device push "$work/logits.txt" "$remote/"
    for backend in cpu vulkan; do
        device shell "cd $remote && THETA_SAMPLES=100 THETA_BACKEND=$backend ./c1 model.gguf logits.txt $sequence"
    done
done
