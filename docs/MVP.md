# Θ Theta · MVP geliştirme planı

**P0 açık.** Hedef, PC veya Android istemcisinden gönderilen bir metin isteğine PC ve en az bir Android worker üzerinde bölünmüş tek bir GGUF modelinden akış halinde yanıt vermek. C2 isteği ve planı yönetir. PC worker da hesaplamaya katılır. Küme üç telefon ve bir tableti tanıyabilmeli. Bir koşuya hangi cihazların gireceğini bellek, model geometrisi ve ölçülen maliyet belirler.

| Bölüm | Durum | Kapanış kanıtı |
|---|---|---|
| P0-A · Altyapı | Linux doğrulandı, fiziksel kabul açık | [K01–K11](acceptance.md), cihaz profilleri ve Wi-Fi raporu |
| P0-B · Dağıtık hesaplama | B1–B3 Linux testleri geçti, sırada B4 | İki ve daha fazla worker ile sayısal doğruluk, iptal ve maliyet raporu |
| P0-C · AI inference | Planlandı | Aynı GGUF ile yerel ve dağıtık yanıt, doğruluk ve performans raporu |
| P1 · İleri seviye | P0 sonrasında | Ölçülen darboğaza göre ayrı tasarım kararı |

Eski [P0 listesi](P0.md) A1–A9 altyapı işlerini kapsar. [R1–R4](architecture/runtime.md) sayısal doğruluk ve model yerleşimi için teknik referanstır. Aşağıdaki B ve C adımları bu işleri uygulama sırasına koyar.

## P0-A · Temel altyapı

İşaretli satırlar belirtilen ortamda sınandı. Kapsamın fiziksel cihaz kısmı ayrıca izlenir.

- [x] Rust C2 Server ve Rust Worker · Linux üzerinde üyelik, plan, iptal ve yeniden başlatma
- [x] React Dashboard · Chromium ile giriş, CSRF, SSE, cihaz yönetimi ve koşu geçmişi
- [x] gRPC kontrol kanalı ve QUIC veri kanalı · mTLS ile sabit katılımcılı U8 aktarımı
- [x] PostgreSQL ve etcd · kalıcı plan, sonuçlar, liderlik, epoch ve kesinti testleri
- [x] SQLite · yerel tercihleri kaydetme ve yeniden açma testi
- [x] Canlı kaynak takibi · Linux heartbeat, bellek bütçesi ve panel güncellemeleri
- [ ] **A10 · Android kabulü.** Flutter ARM64 debug paketi hazır. Fiziksel cihazda mDNS keşfi, QR, Keystore ile mTLS eşleşmesi, iptal ve yeniden kayıt dene. Şarj kesintisi, ekran kilidi, süreç ölümü ve ağ değişiminde worker durumunu izle. Tercihleri yeniden başlatmada doğrula. Android şu an kimlik metadatasını SharedPreferences içinde tutuyor. Bellek ve şarj tercihlerini SQLite'a bağla. Özel anahtar Keystore'da kalır.
- [ ] **A11 · Cihaz benchmarkı.** PC, P1–P3 telefonları ve T1 tablet için tek cihaz matmul süresi, kullanılabilir bellek, pil ve sıcaklığı kaydet. Desteklenmeyen sensörleri gerekçesiyle işaretle. B1 çekirdeği hazır olunca aynı şekillerde ısınma ve üç ölçüm serisi çalıştır. Profil anahtarı cihaz, backend, dtype, şekil ve sürümden oluşur.
- [ ] **A12 · Fiziksel grup.** [N0](research/wifi6.md) loopback tamamlandı. N1–N5'i gerçek arayüzlerle çalıştır. Dört eşten biri kopunca eski plan başarısız olmalı, kalanlarla yeni kimlikte koşu tamamlanmalı. Ham CSV, ortam kaydı ve yeniden üretilebilir özetle ADR-05'i güncelle.

**Sınır.** U8 gidiş dönüşü ağ ölçümüdür. Ayrılmış ağ tamponu tensor bellek havuzunun yalnızca bir parçasıdır. Fiziksel cihaz beklenirken B1–B5 ve C1 yerel olarak ilerleyebilir.

## P0-B · Dağıtık hesaplama motoru

| İş | Uygulama | Kabul testi |
|---|---|---|
| [x] [B1 · Tensor ve bellek havuzu](architecture/runtime.md#b1--yerel-f32-çarpımı) | `crates/tensor`, `backends/ggml`, `backends/cpu`. Önce contiguous F32, shape, stride, dtype, cihaz ve sahiplik. GGML revizyonunu sabitle. Belleği tahsis öncesi bütçele. | Sabit küçük matris CPU sonucuyla eşleşir. Boyut taşması, hatalı stride ve yetersiz bütçe reddedilir. İptal sonrası kullanım başlangıç değerine döner. |
| [x] B2 · Yürütme grafiği | `crates/coordinator`, `worker`, `proto/worker/v1`. Yalnız izinli tensor işlemlerini taşı. Plan özeti, epoch, rank, adım, girdi/çıktı kimlikleri ve son tarih ekle. | Döngü, eksik girdi, eski epoch, yinelenen adım ve desteklenmeyen operatör testleri. Genel amaçlı kod çalıştırma yok. |
| [x] B3 · Broadcast ve dağıtık matmul | Aynı PC'de iki worker. Merkez X'i dağıtır. Her rank kendi W sütunlarını kullanır. Merkez çıktı dilimlerini plan sırasıyla birleştirir. | Aşağıdaki ilk demo tek cihaz referansıyla eşleşir. Sırası değişen yanıt doğru konuma gider. Eksik dilim başarı üretemez. |
| [ ] B4 · Reduce ve All-Reduce | `crates/collectives` ile PC merkezli SUM, ardından broadcast. Ortak boyuta göre bölünmüş matmul katkılarını sabit rank sırasıyla F32 topla. QUIC çerçevesinde dtype, shape, parça sırası ve byte doğrula. | 2, 3 ve 5 rank için her katılımcının sonucu referansla eşleşir. Tekrarlanan katkı iki kez toplanmaz. Büyük tensorlar sınırlı parçalara ayrılır. |
| [ ] B5 · Ağırlıklı bölümleme | `crates/scheduler` A11 profillerinden hesap ve iletişim süresini tahmin eder. Belleği, hizalamayı ve en yavaş rank'ı hesaba katar. Önce sentetik profiller kullan. | Eşit, asimetrik ve yetersiz bellek senaryolarında her eleman tam bir rank'a atanır. Geçersiz grup gerekçeyle elenir. |
| [ ] B6 · Worker kaybı | Hazırlıkta, hesapta ve reduce sırasında ayrı ayrı kopma yarat. Grubu durdur, tamponları bırak, geç paketi reddet. | Sonuç tek terminal kayıttır. Bellek sızıntısı olmaz. Yeni plan eski sonucu kullanamaz. |
| [ ] B7 · Collective benchmarkı | `benchmarks/collectives` ile broadcast, reduce ve all-reduce işlemlerini ayrı ölç. PC loopback, PC + bir Android, ardından uygun gruplar. | Aynı boyutlarda p50/p95/p99, gerçek taşınan byte, doğrulama, doruk bellek ve hata paydası raporlanır. N0–N5 ile karıştırılmaz. |

### İlk geliştirme dilimi · B1 → B2 → B3

[İki Linux worker ile kabul kaydı ve çalıştırma adımları](architecture/matmul.md). B3 iki rank ve sabit şekillerle sınandı. Fiziksel cihaz testi A11–A12 kapsamında açık.

Sabit seed ile X[4,8] ve W[8,7] üret. W'yi 3 ve 4 sütuna böl. İki worker'ın Y[4,3] ve Y[4,4] çıktılarını birleştir. Y[4,7] için bağımsız skaler Rust referansı kullan. İlk F32 örneğinde girdiler [-1,1] aralığında olsun. Her elemanda `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)` koşulunu ara. NaN/Inf her zaman hatadır. Bu eşik diğer dtype veya modellere taşınmaz.

Önce birim testini, sonra gerçek gRPC ve QUIC süreç testini ekle. Kabul kaydında run_id, plan özeti, şekiller, rank başına dilim, en büyük hata ve işlem sonrası kalan rezervasyon bulunsun. B4'te aynı örneği K boyutuna göre bölüp toplama yolunu sınayarak iki dağıtım biçimini ayır.

## P0-C · AI inference

İlk hedef tek küçük dense decoder, tek GGUF varyantı, tek etkin istek ve batch 1. Modeli, tokenizer'ı, lisansını, dosya özetini ve referans sürümlerini C1'de kaydet. Özel runtime GGML kullanır. llama.cpp bağımsız karşılaştırma kaynağıdır.

| İş | Teslim ve kabul koşulu |
|---|---|
| [ ] C1 · GGUF yükleme | `model-manager` metadata, tensor sınırları, dtype, tokenizer ve mimariyi doğrular. Bozuk dosya ya da desteklenmeyen varyant yüklenmez. Yerel CPU'da sabit token dizisi için ilk logits ve top-k değerlerini referansla karşılaştır. |
| [ ] C2 · KV cache ve örnekleme | `inference` içinde prefill, tek token decode, RoPE, KV rezervasyonu, greedy ve sabit seed ile sampling. EOS, bağlam sınırı ve iptali sına. Cache kullanan decode ile baştan hesaplamayı aynı konumda karşılaştır. |
| [ ] C3 · Ağırlık parçalama | `proto/model/v1` manifestinde model özeti, sürüm, tensor aralığı, rank, dtype, hizalama ve parça özeti tut. Shard'ları koşudan önce dağıt. Bozuk, eksik ve yanlış sürümlü parçayı reddet. Sıcak koşuda ağırlık tekrar aktarılmamalı. |
| [ ] C4 · Tensor parallelism | B4–B7 ile attention Q/K/V head gruplarını ve MLP gate/up ara boyutunu böl. Output ve down projection katkılarını all-reduce ile birleştir. GQA, quantization blokları ve rank başına KV sınırını koru. Bias ve residual bir kez uygulanır. Katman çıktısı ve logits için önceden belirlenmiş toleransları doğrula. |
| [ ] C5 · Dağıtık token döngüsü | Merkez tek token seçer, rank'lara iletir. Tüm rank'lar aynı konumu onaylar. Kopma halinde eski KV geçersiz olur. Yeni istek açıkça başlatılır. Kısmi yanıt tamamlanmış sayılmaz. |
| [ ] C6 · Akış ve API | `proto/inference/v1` ile istek, token, iptal ve hata akışını tanımla. C2'de [model listesi](https://platform.openai.com/docs/api-reference/models/list) ve [sohbet](https://platform.openai.com/docs/api-reference/chat/create) için aşağıdaki alt kümeyi uygula. React ve Flutter istemcilerinden aynı isteği doğrula. |
| [ ] C7 · Karşılaştırma | `benchmarks/inference` aynı model, prompt, context, seed ve çıktı uzunluğuyla PC ve dağıtık koşuları dönüşümlü çalıştırır. Soğuk yükleme ve sıcak üretimi ayır. TTFT, prefill ve decode token/s, token aralığı p95, bellek, trafik ve hata oranını raporla. |

**API kabulü.** `GET /v1/models` hazır modelleri listeler. `POST /v1/chat/completions` en az `model`, `messages`, `max_tokens`, `temperature` ve `stream` destekler. Normal yanıtta `choices[].message.content`, SSE'de `choices[].delta.content`, bitiş nedeni ve `[DONE]` sınanır. Akışlı ve akışsız greedy metin eşleşmeli. Yetkisiz erişim, bilinmeyen model, desteklenmeyen alan ve istemci kopması test edilir. API kimliğini operatör oturumundan ayır. Prompt ve yanıt içeriğini varsayılan olarak loglama.

**P0 kapanışı.** A, B ve C kabul kayıtları aynı sürümde yeniden üretilebilir olmalı. Telefon ve PC'den istek, en az iki fiziksel cihazda ortak hesap, doğrulanmış token akışı ve kontrollü arıza demosu zorunlu. Hız artışı şart değil. Yalnız dağıtık düzende belleğe sığan model için kapasite kazanımı raporla. Ölçümler hız avantajı göstermiyorsa PC yolunu varsayılan tut.

## P1 · P0 sonrasında

| Alan | İşler | Başlama gerekçesi |
|---|---|---|
| Yerleşim | Pipeline Parallelism, Hybrid Parallelism | B7 ve C7'de katman başına iletişim maliyeti baskınsa |
| Esneklik | Dynamic resharding, model cache migration | Grup değişiminde yeniden yükleme süresi ölçülmüşse |
| Süreklilik | Multi-C2 HA | İkinci bağımsız sunucu ve lider kaybı test ortamı varsa |
| Üretim | Speculative decoding, continuous batching | Tek istekte doğruluk sabitse ve gecikme veya kuyruk maliyeti ölçülmüşse |
| Planlama | Topology-aware scheduling, energy-aware scheduling | Bağlantı, pil ve termal profilleri güvenilir şekilde tekrarlanabiliyorsa |
| Donanım | NPU backend | Hedef cihazda operatör kapsamı, doğruluk ve aktarım maliyeti sınanabiliyorsa |
