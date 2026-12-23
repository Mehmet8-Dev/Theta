# GGML üzerinde özel inference runtime'ı

**Kapsam** • Yalnızca AI inference. P0 altyapısında çalışan ilk yük deterministik byte dizisidir. Aşağıdaki R1–R4 işleri sonraki hesaplama ve model aşamalarını tarif eder. Sayısal doğruluk testi geçmeden performans sonucu kabul edilmez.

## Sahiplik

| Bileşen | Sorumluluk |
|---|---|
| Rust model-manager | GGUF metadata ve desteklenen mimari kontrolü, dosya ve shard hash'leri, yerleşim manifesti |
| Rust inference | model grafiği, prefill, decode, KV cache bütçesi, örnekleme ve iptal |
| Rust scheduler ve collectives | rank ataması, bölüm sınırları, işlem sırası, bekleme süresi ve grup iptali |
| backends/ggml | [GGML](https://github.com/ggml-org/ggml) C API bağları, sahiplik ve grafik yürütme |
| backends/cpu, cuda, vulkan | [C1 projeksiyonları](../../benchmarks/inference/c1/backends.md) için GGML CPU, CUDA PTX ve Vulkan WGSL yürütme |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | mimari ve tokenizer davranışı için kaynak okuma, bağımsız referans çıktısı |

llama.cpp sunucusu veya RPC katmanı ürünün zorunlu bağımlılığı olmayacak. İlk entegrasyonda GGML commit'i, derleyici seçenekleri, desteklenen backend'ler ve llama.cpp referans commit'i kayda alınır. Kaynak taşınırsa lisans, telif bildirimi ve dosya kökeni incelenip korunur. GGML, kendi [MIT lisansını](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/LICENSE) koruyan bir Git alt modülüdür. [C1 referansında](../../benchmarks/inference/c1/README.md) llama.cpp b6000 ve Stories260K F32 sabitlendi.

## R1 · Yerel doğruluk referansı

- Bir küçük dense decoder ve tek GGUF varyantı seç. İlk seçim için tokenizer, RoPE, GQA head sayıları ve quantization bloklarını incele. Desteklenmeyen model sessiz dönüştürülmez.
- CPU'da küçük sabit matris → tek katman → tek token → kısa deterministik decode sırasını izle. Ardından CUDA ve Android CPU/Vulkan uyumluluğunu ölç.
- Sabit token ID girdisiyle llama.cpp referansının logits ve top-k değerlerini karşılaştır. Tokenizer ve özel token davranışını ayrıca sına. Dtype başına mutlak ve göreli toleransı referans koşularından belirleyip testten önce sabitle. NaN/Inf ve boyut farkı koşulsuz hata.
- FFI'da pointer'lar yerel adaptörde kalır. Graph, backend ve buffer ömürleri sahiplik tipleriyle bağlanır. GPU işi bitmeden tamponu havuza iade etme. Async ağ görevinde uzun GPU/CPU çağrısı çalıştırma.

## R2 · Gerçek tensor paralelliği

İlk prototip iki rank ile aynı PC'de çalışır. Sonra PC ve tek Android, en son uygun diğer cihazlar eklenir. Ağırlıklar önceden dağıtılır. Her adımda yalnızca gerekli aktivasyon ve kontrol verisi aktarılır.

1. Attention Q/K/V projeksiyonlarını head gruplarına göre böl. GQA'nın paylaşılan KV head'lerini ve her rank'ın cache bütçesini açıkça tanımla.
2. Yerel attention çıktısını output projection'ın karşılık gelen girdi dilimiyle çarp. Kısmi katkıları topla ve sonucu tüm katılımcılara dağıt.
3. MLP gate/up çıkışlarını aynı ara boyut dilimlerine ayır. Yerel aktivasyon ve down projection sonrasında ikinci toplama ve dağıtımı uygula. Residual ve varsa bias katkısı bir kez uygulansın.
4. Tek cihaz grafiğiyle katman sınırlarında karşılaştır. Önce F32, sonra hedef dtype ve quantization için aynı testleri çalıştır.

Her matrisi yüzdeyle rastgele kesmek geçersiz olabilir. Planlayıcı blok hizasını, head bölünebilirliğini, backend desteğini ve boş belleği kontrol eder. Beş cihaz bağlı olsa bile geçerli grup daha küçük olabilir.

## R3 · Yaşam döngüsü ve hata yönetimi

Model parçaları, KV cache, activation, backend scratch, GPU staging ve ağ tamponlarına ayrı bütçe ayır. CPU/GPU ortak bellek kullanan cihazlarda aynı alanı iki kez sayma. Yükleme öncesi bütçe kontrolüne ek olarak gerçek yüksek su seviyesini kaydet.

Bir rank koparsa etkilenen grup durur. Parça hash'i, plan sürümü, katman, token konumu ve epoch eşleşmeden KV tekrar kullanılamaz. İlk sürümde gerekirse yeni planla prompttan başla. Kısmi sonuçları tek bir yanıtmış gibi birleştirme.

## R4 · Strateji kararı

PC CPU+GPU referansını aynı GGUF, context, prompt ve üretim uzunluğu ile kıyasla. TTFT, tokenlar arası p95 gecikme, üretim hızı ve doruk bellek ayrı raporlanır. Tensor paralelliği öncelikli deneydir. PC'ye sığmayan modelin çalışabilmesi kapasite kazanımıdır. Hız iddiası yalnızca iki tarafta da çalışan aynı modelle yapılır. Alternatif katman yerleşimi için yeni bir ADR açılır.

## B1 · Yerel F32 çarpımı

[GGML v1.3.0](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942) alt modül olarak sabitlendi. [CMake ayarları](../../backends/ggml/CMakeLists.txt) statik CPU kütüphaneleri üretir. Yerel işlemciye özel derleme, OpenMP ve harici BLAS kapalıdır. Bu yol tek iş parçacıklı doğruluk referansıdır.

- [Tensor](../../crates/tensor/src/lib.rs) 1–4 eksenli, sıfır boyut içermeyen, satır öncelikli F32 veriyi sahiplenir. Stride eleman sayısıyla ifade edilir. Çarpım yalnızca iki boyutlu tensör kabul eder.
- [Havuz](../../crates/tensor/src/pool.rs) etkin ve önbellekteki tamponların toplamını sınırlar. Aynı boyutlu tamponlar yeniden tahsiste sıfırlanır. İptalde etkin kullanım başlangıç değerine döner. Boş tamponlar için `Pool::trim` kullanılabilir. Limit süreç RSS'ini, GGML'nin iç kontrol nesnelerini ve QUIC bütçesini kapsamaz.
- [CPU adaptörü](../../backends/cpu/src/lib.rs) X[M,K] ve W[K,N] alır. W'yi [GGML çağrısı](../../backends/ggml/bridge.c) için [N,K] biçiminde hazırlar. Çıktı, dönüştürülmüş ağırlıklar, hizalı grafik alanı ve istenen geçici çalışma belleği havuzdan alınır. Yerel hesaplama grafiği tek matris çarpımına aittir. Dağıtık yürütme grafiği [B2–B3](matmul.md) kapsamında uygulanır.
- `matmul_cancellable` hazırlıkta, en fazla 32 satırlık yerel çağrıların arasında ve dönüşte iptali kontrol eder. Devam eden bir C çağrısı bitmeden kaynakları bırakmaz. Worker bu senkron hesabı Tokio spawn_blocking ile ayrı bir iş parçacığında çalıştırır.

### Doğrulama

```sh
git submodule update --init third_party/ggml
cargo test --locked -p infer-tensor -p infer-cpu -- --nocapture
cargo test --release --locked -p infer-tensor -p infer-cpu
```

[CPU testleri](../../backends/cpu/tests/matmul.rs) sabit tohumlu F32 girdiler için bağımsız F64 skaler çarpımı kullanır. Linux'ta X[4,8] × W[8,7] örneğinde en büyük mutlak hata yaklaşık 7,21 × 10⁻⁸ çıktı. Her eleman için kabul koşulu `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)`. NaN ve sonsuz değerler reddedilir. İlk blok sonrası iptal, arena tahsisinde bütçe tükenmesi ve ardından tekrar kullanım da sınanır.

Android ARM64 için Linux üzerinde NDK 27.3.13750724, API 24 ve Rust hedefi kurulu olmalı. Aşağıdaki komut yalnızca test programını derler. B3 ile GGML, Android worker derlemesine dahil edildi. Fiziksel cihaz ölçümü A11 kapsamında açık.

```sh
export NDK="$ANDROID_HOME/ndk/27.3.13750724"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang"
cargo test --no-run --locked --target aarch64-linux-android -p infer-cpu
```
