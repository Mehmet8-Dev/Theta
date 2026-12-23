# P0-C1 · Stories260K CPU doğruluk referansı

[CPU, CUDA ve Vulkan karşılaştırması](backends.md)

Depo kökünde GGML alt modülü hazırken Linux x86-64 üzerinde çalıştır. Rust 1.88, Git, curl, CMake, g++, Python 3 ve AVX2 destekli CPU kullanıldı. İlk çalıştırma ağ erişimi gerektirir. Model, llama.cpp ve derleme dosyaları ayrı geçici dizinde kalır.

```sh
benchmarks/inference/c1/check.sh "$(mktemp -d)"
```

## Sabit profil

- [Karpathy TinyLlamas](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) Stories260K ağırlıklarının [kaynak model kartı](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/README.md) MIT lisansı bildirir. Karşılaştırmada 48 tensorun her birinin bayt dizisi kaynak stories260K.bin içinde bulundu.
- [GGUF v3 test dosyası](https://huggingface.co/ggml-org/models/blob/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf) 1.185.376 bayt. SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. Dönüştürülmüş dosyanın deposu bu örneği CI için sunar. Yalnız test amacıyla indir. Ağırlıkları Git'e ekleme.
- [GGML v1.3.0](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942) işlemci backend'i ile [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/tree/4762ad7316dcdec20016ab5985fb46a27902204d) bağımsız referansı kullanılır. Her iki tarafta tek CPU iş parçacığı, F32 ve kapalı OpenMP kullanılır. Referansın derleme seçenekleri check.sh içinde, Theta seçenekleri backends/ggml/CMakeLists.txt içindedir.
- Llama, 5 katman, 64 boyut, 8 sorgu ve 4 KV başlığı, RoPE boyutu 8, FFN genişliği 172. Tokenizer 512 girişlidir. UNK/BOS/EOS kimlikleri 0/1/2. Kaynak ikili başlığı 512, GGUF 2048 bağlam bildirir. C1 en fazla 128 token kabul eder. Uzun bağlam doğrulanmadı.

Yükleyici yalnız bu dosyanın metadata sırasını, tensor yerleşimini ve özetini kabul eder. Rust her katmanda RMSNorm, RoPE, nedensel GQA, SwiGLU ve residual işlemlerini yürütür. Matris çarpımları GGML üzerinde yapılır. llama.cpp ayrı bir süreçte yalnız referans üretir. Son konumdaki tüm logits ve en yüksek beş kimlik karşılaştırılır. Boyut farkı, sonlu olmayan değerler ve sıra farkı hatadır. Her logit için sınır `|a-ref| <= 1e-4 + 1e-5 × |ref|`.

## Yerel sonuçlar

| Token kimlikleri | Logits | En büyük mutlak hata | Ortak ilk beş |
|---|---:|---:|---|
| 1 | 512 | 2,861023 × 10⁻⁶ | 403, 385, 410, 317, 407 |
| 1 260 300 400 | 512 | 5,245209 × 10⁻⁶ | 428, 360, 400, 429, 364 |
| 1 511 42 259 3 4 5 6 | 512 | 4,768372 × 10⁻⁶ | 419, 269, 421, 426, 266 |

BOS sonrası ilk tahmin 403 (`▁Once`). On olumsuz kontrol kesik dosya, mimari, BOS, şekil, dtype, offset, ağırlık bozulması, geçersiz token, hatalı logits boyutu ve NaN durumlarını kapsar. Metin kodlama, kalıcı KV önbelleği ve çok adımlı üretim C2 kapsamındadır.
