# GGML üzerinde özel inference runtime'ı

**Kapsam** • Yalnızca AI inference. P0 altyapısında çalışan ilk yük deterministik byte dizisidir. Aşağıdaki R1–R4 işleri sonraki hesaplama ve model aşamalarını tarif eder. Sayısal doğruluk testi geçmeden performans sonucu kabul edilmez.

## Sahiplik

| Bileşen | Sorumluluk |
|---|---|
| Rust model-manager | GGUF metadata ve desteklenen mimari kontrolü, dosya ve shard hash'leri, yerleşim manifesti |
| Rust inference | model grafiği, prefill, decode, KV cache bütçesi, örnekleme ve iptal |
| Rust scheduler ve collectives | rank ataması, bölüm sınırları, işlem sırası, bekleme süresi ve grup iptali |
| backends/ggml | [GGML](https://github.com/ggml-org/ggml) C API bağları, sahiplik ve grafik yürütme |
| backends/cpu, cuda, vulkan | aynı GGML revizyonunun cihaz yetenekleri ve buffer yönetimi |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | mimari ve tokenizer davranışı için kaynak okuma, bağımsız referans çıktısı |

llama.cpp sunucusu veya RPC katmanı ürünün zorunlu bağımlılığı olmayacak. İlk entegrasyonda GGML commit'i, derleyici seçenekleri, desteklenen backend'ler ve llama.cpp referans commit'i kayda alınır. Kaynak taşınırsa lisans, telif bildirimi ve dosya kökeni incelenip korunur. Bu iskelet üçüncü taraf kodu içermez.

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
