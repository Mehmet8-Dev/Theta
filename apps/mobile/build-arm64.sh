#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ndk="${NDK:-${ANDROID_HOME:?Set ANDROID_HOME}/ndk/27.3.13750724}"
export NDK="$ndk"
bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
export CC_aarch64_linux_android="$bin/aarch64-linux-android24-clang"
export AR_aarch64_linux_android="$bin/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
cargo build --locked --target aarch64-linux-android --release -p infer-mobile-ffi
cargo build --locked --target aarch64-linux-android --release -p infer-inference --example c5
cargo build --locked --target aarch64-linux-android --release -p infer-inference --example stage
install -Dm755 "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/release/examples/stage" \
    apps/mobile/android/app/src/main/jniLibs/arm64-v8a/libtheta_stage.so
install -Dm755 "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/release/libinfer_mobile_ffi.so" \
    apps/mobile/android/app/src/main/jniLibs/arm64-v8a/libinfer_mobile_ffi.so
cd apps/mobile
flutter pub get --enforce-lockfile
flutter build apk --no-pub --debug --target-platform android-arm64
