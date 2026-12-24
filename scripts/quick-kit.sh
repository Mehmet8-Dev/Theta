#!/usr/bin/env bash
# Build fresh binaries and publish only the allowlisted runtime files.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-Theta-Linux-x86_64.tar.gz}
[[ $(uname -sm) == 'Linux x86_64' ]]
cargo build --locked -p c2-server -p infer-cli -p worker-daemon
cargo build --locked -p infer-model-manager --example c3 -p infer-inference --example c5
cargo build --release --locked -p infer-inference --example stage
npm --prefix apps/dashboard run build
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root=$stage/theta
mkdir -p "$root"/{bin,apps/dashboard,infrastructure/docker}
for name in c2-server infer-cli worker-daemon; do
    strip --strip-debug -o "$root/bin/$name" "${CARGO_TARGET_DIR:-target}/debug/$name"
    chmod 755 "$root/bin/$name"
done
mkdir -p "$root"/{bin/examples,benchmarks/collectives,benchmarks/inference/{c5,c6}}
for name in c3 c5; do
    strip --strip-debug -o "$root/bin/examples/$name" "${CARGO_TARGET_DIR:-target}/debug/examples/$name"
    chmod 755 "$root/bin/examples/$name"
done
cp benchmarks/collectives/run.py "$root/benchmarks/collectives/"
cp benchmarks/inference/c5/run.py "$root/benchmarks/inference/c5/"
cp benchmarks/inference/c6/{android,launch}.py "$root/benchmarks/inference/c6/"
if [[ -n ${THETA_ANDROID_RANK:-} ]]; then
    install -Dm755 "$THETA_ANDROID_RANK" "$root/bin/android/c5"
fi
install -Dm755 "${CARGO_TARGET_DIR:-target}/release/examples/stage" "$root/bin/examples/stage"
if [[ -n ${THETA_ANDROID_STAGE:-} ]]; then
    install -Dm755 "$THETA_ANDROID_STAGE" "$root/bin/android/stage"
fi
mkdir "$root/theta_model"
cp theta_model/*.py "$root/theta_model/"
cp theta theta_ops.py LICENSE "$root"
git rev-parse HEAD > "$root/VERSION"
cp docs/quick-start.md "$root/README.md"
cp infrastructure/docker/compose.yaml "$root/infrastructure/docker/"
cp -r apps/dashboard/dist "$root/apps/dashboard/"
if [[ -n ${THETA_APK:-} ]]; then cp "$THETA_APK" "$root/Theta.apk"; fi
tar -czf "$output" -C "$stage" theta
