# Theta ile GGUF çıkarımı

## Theta model motoru

```sh
./theta model inspect model.gguf
./theta model quantize model.gguf compact.gguf Q4_K_M
./theta model run compact.gguf --ranks 3 --repeat 2 --tokens 24
./theta model run compact.gguf --ranks 3 --hybrid --backends cuda:0,vulkan:0,cpu
./theta up --model compact.gguf --parallel pipeline
```

`--ranks 3` aynı bilgisayarda üç süreç açar. Android için debug APK’da worker’ı başlat. İlk dağıtımda yetkili USB üzerinden `./theta model run compact.gguf --hub PC_IP --android SERI --apk --backends cpu,vulkan --repeat 2` kullan. Her ek Android için bir `--android` ve bir backend ekle. Cihaz eşleştirmek tek başına model aktarmıyor. Android’de servis durunca model kapanır.

`model serve` ve `up --parallel pipeline` yerel API’yi 127.0.0.1 üzerinde açar. Anahtar veri dizinindeki `api-token` dosyasındadır. Model adı dosyanın uzantısız adıdır. Bu mod düz metin ve greedy üretim içindir. Streaming, araç çağrıları ve modele özel sohbet şablonları henüz desteklenmez. Varsayılan `up --model` yolu eski Stories260K tensor akışıdır.

### Destek ve maliyet

- `theta_model` küçük uçlu GGUF v3 dizinini, tensor sınırlarını ve dense Llama şekillerini doğrular. Standart RoPE, tam dikkat, GQA, SentencePiece BPE ve sınırlı GPT-2 BPE desteklenir. MoE, kayan pencere ve diğer mimariler kapsam dışıdır.
- Rust CPU motoru paketli blokları doğrudan okur. Q8_0 ve Q4_K_M yazıcı F32, F16 veya BF16 kaynak alır. Theta Q4_K_M politikası 256’ya bölünebilen satırlarda Q4_K ve seçili Q6_K, diğerlerinde mümkünse Q8_0 kullanır. Vektörler korunur. Tip dağılımını komut çıktısından kontrol et.
- CUDA ve Vulkan Q8_0, Q4_K, Q6_K ve Q5_0 bloklarını doğrudan okur. Diğer GPU projeksiyonları F32’ye açılır. Embedding ve KV CPU’dadır. Paylaşılan çıktı tablosunun desteklenen sıkıştırılmış biçimlerde bir kopyası GPU’ya yüklenir. `--memory` her süreç için MiB cinsinden ağırlık ve KV bütçesidir. Sürücü ve geçici tamponlar ayrıca yer kaplar.
- Başlangıç ölçümü ve dinamik programlama 1–4 ardışık katman grubu seçer. `--profile` JSON dizisinde süreç başına `ns` (katman), `network_ns` (aktarım, varsayılan sıfır), `budget` (bayt) verilebilir. Android’de profil verilmezse dört ping örneğinin medyanı kullanılır. Ölçüm alınamazsa uyarı yazılır. Çalışırken katman taşıma yoktur.
- Pipeline prefill sırasında iki tokenı örtüştürebilir. `--window 1` bunu kapatır. Hibrit yol ilk katmanın FFN matrislerini blok hizalı böler, kısmi sonuçları merkezde toplar ve diğer katmanlarda pipeline kullanır. Decode her token için mutabakat bekler. Bu iki plan All-Reduce çağırmaz.
- `forward_ns` içindeki `gpu_dispatch_ns` kopyalar dahil ana işlemcinin beklediği süredir. `transfer_wait_ns` uzak hesaplamayı da içerebilir. `token_sync_ns` mutabakatı ölçer. Sayaçlar toplanarak saf ağ gecikmesi bulunamaz. Aynı süreç ve bağlantılar istekler arasında korunur, KV sıfırlanır. Hata alan grup yeniden başlatılmalıdır.

### Optimizasyonları deneme

```sh
./theta model run model.gguf --backends cuda:0 --tokens 24 --repeat 4
./theta model run model.gguf --backends cuda:0 --speculate
./theta model run model.gguf --ranks 3 --also "The planet" --also "To make bread"
./theta model serve model.gguf --backends cuda:0 --continuous
THETA_BACKEND=cuda:0 cargo test -p infer-inference --release --test packed_gpu -- --ignored
THETA_BACKEND=vulkan:0 cargo test -p infer-inference --release --test packed_gpu -- --ignored
```

Aynı blok tipinde ve boyut sınırları içinde Q/K/V tek projeksiyonda hesaplanır. FFN gate ve up çarpımları ile SwiGLU tek çekirdekte birleşir. Uyumlu down projeksiyonu ara sonucu cihaz belleğinden okur. Normalizasyon, RoPE ve dikkat için ana bellek kullanımı sürer.

Üç veya dört süreçte ara aktivasyonlar komşu aşamalar arasında doğrulanmış QUIC bağlantısıyla gider. Sonuç, hibrit Reduce ve token onayı merkezden geçer. İstemci yalıtımı bulunan ağlarda `--relay` ile merkez üzerinden aktarımı seç. Tüm aşamalar aynı sürümden olmalı. `--apk` güncel gömülü ARM64 motoru gerektirir. Bu seçenek olmadan ADB geçici dizini kullanılır.

`--also` bekleyen metinleri sıraya ekler. `--continuous` iki etkin sıra ve sınırlı bekleme kuyruğu kullanır. Yeni işler uygun boşlukta dört mikro adımdan birinde gruba katılabilir. Bir grupta en çok 32 istek vardır. Girdi ve üretim sınırlarının toplamı ortak bağlam bütçesini aşamaz. KV her istek için ayrıdır. HTTP yanıtları grup sonuçları doğrulandıktan sonra gönderilir. `aggregate_tps` tüm isteklerin toplam üretimini geçen süreye böler.

`--speculate` son 2–5 tokenın geçmişteki eşleşmesinden bir sonraki tokenı önerir. Ana model tahmini doğrular, uyuşmazlıkta her cihaz fazla KV kaydını siler. `proposed` ve `accepted` sayaçlarını ve süreyi birlikte incele. Düşük isabet oranında bu seçenek yavaşlatabilir. İki özellik de iki yuvalı pipeline gerektirir. Hibrit mod tek yuva kullanır.

## R1 · Yerel doğruluk referansı

- Bir küçük dense decoder ve tek GGUF varyantı seç. İlk seçim için tokenizer, RoPE, GQA head sayıları ve quantization bloklarını incele. Desteklenmeyen model sessiz dönüştürülmez.
- CPU'da küçük sabit matris → tek katman → tek token → kısa deterministik decode sırasını izle. Ardından CUDA ve Android CPU/Vulkan uyumluluğunu ölç.
- Sabit token ID girdisiyle sabit C1 referansının logits ve top-k değerlerini karşılaştır. Tokenizer ve özel token davranışını ayrıca sına. Dtype başına mutlak ve göreli toleransı referans koşularından belirleyip testten önce sabitle. NaN/Inf ve boyut farkı koşulsuz hata.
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

Theta CPU backend’i F32 çarpımını Rust ile hesaplar.

- [Tensor](../../crates/tensor/src/lib.rs) 1–4 eksenli, sıfır boyut içermeyen, satır öncelikli F32 veriyi sahiplenir. Stride eleman sayısıyla ifade edilir. Çarpım yalnızca iki boyutlu tensör kabul eder.
- [Havuz](../../crates/tensor/src/pool.rs) etkin ve önbellekteki tamponların toplamını sınırlar. Aynı boyutlu tamponlar yeniden tahsiste sıfırlanır. İptalde etkin kullanım başlangıç değerine döner. Boş tamponlar için `Pool::trim` kullanılabilir. Limit süreç RSS'ini, sürücü belleğini ve QUIC bütçesini kapsamaz.
- [CPU adaptörü](../../backends/cpu/src/lib.rs) X[M,K] ve W[K,N] alır. Dağıtık matris çarpımı [B2–B3](matmul.md) bölümünde açıklanır.
- `matmul_cancellable` hazırlıkta, en fazla 32 satırlık yerel çağrıların arasında ve dönüşte iptali kontrol eder. Devam eden bir C çağrısı bitmeden kaynakları bırakmaz. Worker bu senkron hesabı Tokio spawn_blocking ile ayrı bir iş parçacığında çalıştırır.

### Doğrulama

```sh
cargo test --locked -p infer-tensor -p infer-cpu -- --nocapture
cargo test --release --locked -p infer-tensor -p infer-cpu
```

[CPU testleri](../../backends/cpu/tests/matmul.rs) sabit tohumlu F32 girdiler için bağımsız F64 skaler çarpımı kullanır. Linux'ta X[4,8] × W[8,7] örneğinde en büyük mutlak hata yaklaşık 7,21 × 10⁻⁸ çıktı. Her eleman için kabul koşulu `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)`. NaN ve sonsuz değerler reddedilir. İlk blok sonrası iptal, arena tahsisinde bütçe tükenmesi ve ardından tekrar kullanım da sınanır.

Android ARM64 için Linux üzerinde NDK 27.3.13750724, API 24 ve Rust hedefi kurulu olmalı. Aşağıdaki komut yalnızca test programını derler. B3 ile CPU desteği, Android worker derlemesine dahil edildi. Fiziksel cihaz ölçümü A11 kapsamında açık.

```sh
export NDK="$ANDROID_HOME/ndk/27.3.13750724"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang"
cargo test --no-run --locked --target aarch64-linux-android -p infer-cpu
```
