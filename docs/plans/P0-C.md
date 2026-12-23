# P0-C · AI inference

[Ana plan](../MVP.md) · [R1–R4 teknik tasarımı](../architecture/runtime.md) · [Hesaplama motoru](P0-B.md)

**Hedef** — PC veya Flutter istemcisinden tek bir istek gönder. PC ve en az bir Android worker aynı GGUF modelini paylaşsın. Kullanıcı doğrulanmış yanıtı token akışı olarak alsın. İlk sürüm tek küçük dense decoder, tek GGUF varyantı, tek etkin istek ve batch 1 ile sınırlı. C1 için [Stories260K F32](../../benchmarks/inference/c1/README.md) seçildi.

## Yerel doğruluk · C1–C2

- [x] **C1 · GGUF model loading** — `crates/model-manager` içinde mimariyi, tensor sınırlarını, dtype ve tokenizer metadatasını denetle. Mimari, model lisansı, dosya özeti, GGML ve llama.cpp sürümlerini sabitle. Eksik veya bozuk dosya ile desteklenmeyen mimariyi reddet. Sabit token girdisinde ilk logits ve top-k sonuçlarını llama.cpp ile karşılaştır.
- [ ] **C2 · KV cache management** — `crates/inference` içinde prefill ve tek token decode uygula. Katman, KV head, konum ve dtype üzerinden belleği önceden hesapla. Önbellekli decode sonucunu aynı dizinin baştan hesaplanmasıyla karşılaştır. Bağlam sınırında ve iptalde rezervasyonları geri ver.
- [ ] **C2 · Token sampling** — Greedy ve sabit tohumlu örnekleme ekle. Tokenizer dönüşümünü, özel token'ları, EOS ve üretim sınırını test et. Aynı koşullarda deterministik diziyi tekrar üret.

C1, B1 ile başlayabilir. C2 için önce C1'in yerel referansları geçmeli. İş numarası C2 bu belgede ikinci geliştirme adımıdır. Sunucudan söz ederken “C2 sunucusu” kullanılır.

## Dağıtık yürütme · C3–C5

- [ ] **C3 · Model weight sharding** — C1 ve B5 sonrasında `proto/model/v1` için manifest oluştur. Model özeti, sürüm, tensor aralığı, dtype, rank, blok hizası ve parça özetini kaydet. Bozuk veya yanlış sürümlü parçayı reddet. Sıcak koşuda ağırlıklar tekrar taşınmamalı.
- [ ] **C4 · Tensor Parallelism** — C2–C3 ve B4–B7 sonuçlarıyla sabit bir rank grubu seç. Ağırlık, KV, aktivasyon, çalışma alanı ve ağ tamponlarının toplamını cihaz bütçesiyle sınırla. İlk testi iki yerel rank ile yap. Ardından PC ve tek Android'e geç.
- [ ] **C4 · Distributed attention ve MLP** — Q/K/V projeksiyonlarını GQA head gruplarına göre, gate/up projeksiyonlarını aynı ara boyut dilimine göre böl. Output ve down projection katkılarını ayrı All-Reduce adımlarında topla. Bias ve residual bir kez uygulanmalı. Her katmanda yerel referansla karşılaştır.

**C5 · Dağıtık token döngüsü** — Merkez tek token seçip yayınlar. Rank'lar aynı konumu onaylar. Kopma durumunda koşuyu sonlandır. Eski epoch, plan, model veya konuma ait KV verisini yeniden kullanma. Yeni istek kendi kimliğiyle başlamalı.

**Sayısal kabul** — Her dtype için toleransı testten önce referans örnekleriyle sabitle. Katman çıktılarında ve logits değerlerinde boyut farkını, NaN ve sonsuz değerleri hata say. İlk ayrışan katmanı, token konumunu ve en büyük hatayı raporla.

## Kullanıcıya yanıt ve karşılaştırma · C6–C7

- [ ] **C6 · Streaming response** — `proto/inference/v1` üzerinde istek, token, iptal, hata ve bitiş mesajlarını tanımla. React ve Flutter'da sıralı metin göster. Greedy modunda akışlı ve akışsız yanıt birleşince aynı olmalı. İstemci ayrıldığında gereksiz üretimi durdur.
- [ ] **C6 · OpenAI uyumlu temel API** — C2 sunucusunda [model listesi](https://platform.openai.com/docs/api-reference/models/list) ve [sohbet](https://platform.openai.com/docs/api-reference/chat/create) alt kümesini uygula. API erişimini operatör oturumundan ayır. Varsayılan loglara prompt ve yanıt yazma.
- [ ] **C7 · Local ve distributed benchmark karşılaştırması** — `benchmarks/inference` içinde aynı model, prompt, bağlam, seed ve çıktı uzunluğuyla PC ve dağıtık koşuları dönüşümlü çalıştır. Soğuk yüklemeyi sıcak üretimden ayır.

| API deneyi | Beklenen davranış |
|---|---|
| `GET /v1/models` | Yalnız hazır modeller listelenir. |
| `POST /v1/chat/completions` | `model`, `messages`, `max_tokens`, `temperature` ve `stream` desteklenir. Normal sonuç `choices[].message.content` içinde döner. |
| `stream=true` | SSE içinde `choices[].delta.content`, bitiş nedeni ve başarılı kapanışta `[DONE]` gelir. |
| Yetkisiz istek, bilinmeyen model, desteklenmeyen alan, kopma | Açık hata üret. Başarısız akışı tamamlanmış yanıt olarak kaydetme. |

**C7 çıktısı** — İlk token süresi, prefill ve decode token/s, token aralığı p95, tepe bellek, ağ trafiği ve hata oranını aynı tabloda ver. Hız artışı için iki tarafta da çalışan aynı modeli kullan. Yalnız dağıtık düzende belleğe sığan bir modeli kapasite kazanımı olarak raporla.
