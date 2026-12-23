#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=${1:?provide a scratch directory outside Git}
mkdir -p "$work"
work=$(realpath "$work")
model="$work/model.gguf"
rev=4762ad7316dcdec20016ab5985fb46a27902204d
if [[ ! -f $model ]]; then
    curl --fail --location --retry 3 https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf -o "$model.part"
    mv "$model.part" "$model"
fi
echo "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d  $model" | sha256sum -c -
test "$(git -C third_party/ggml rev-parse HEAD)" = 1b7fc2e968acd728a254926a97e673ce375e0942
if [[ ! -d $work/llama ]]; then
    git clone --depth 1 -b b6000 https://github.com/ggml-org/llama.cpp "$work/llama"
fi
test "$(git -C "$work/llama" rev-parse HEAD)" = "$rev"
cmake -S "$work/llama" -B "$work/build" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --target llama -j4
g++ -std=c++17 -I"$work/llama/include" -I"$work/llama/ggml/include" benchmarks/inference/c1/reference.cpp \
    -L"$work/build/bin" -Wl,-rpath,"$work/build/bin" -lllama -o "$work/oracle"
cargo build --locked -p infer-inference --example c1
binary="${CARGO_TARGET_DIR:-target}/debug/examples/c1"
for sequence in "1" "1 260 300 400" "1 511 42 259 3 4 5 6"; do
    read -ra ids <<< "$sequence"
    "$work/oracle" "$model" "${ids[@]}" > "$work/logits.txt" 2>"$work/oracle.log"
    "$binary" "$model" "$work/logits.txt" "${ids[@]}"
done
python3 -B benchmarks/inference/c1/reject.py "$binary" "$model" "$work/logits.txt"
