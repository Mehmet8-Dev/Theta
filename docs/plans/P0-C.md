# P0-C · AI inference

[Ana plan](../MVP.md) · [R1–R4 teknik tasarımı](../architecture/runtime.md) · [Hesaplama motoru](P0-B.md)

**GPU durumu** — [Worker ve model çalıştırma](../quick-start.md#gpu) artık CPU, CUDA ve Vulkan seçeneklerini destekler. C6 geçici Android grubu ADB simülasyonunda sınandı. Fiziksel Android ve kayıtlı worker’lara otomatik model ataması açık.

**Hedef** — Yerel CLI aracından C2 API’sine tek bir istek gönder. PC ve en az bir Android worker aynı GGUF modelini paylaşsın. Kullanıcı doğrulanmış yanıtı token akışı olarak alsın. İlk sürüm tek küçük dense decoder, tek GGUF varyantı, tek etkin istek ve batch 1 ile sınırlı. C1 için [Stories260K F32](../../benchmarks/inference/c1/README.md) seçildi.

## Yerel doğruluk · C1–C2

- [x] **C1 · GGUF model loading** — `crates/model-manager` içinde mimariyi, tensor sınırlarını, dtype ve tokenizer metadatasını denetle. Mimari, model lisansı, dosya özeti, GGML ve llama.cpp sürümlerini sabitle. Eksik veya bozuk dosya ile desteklenmeyen mimariyi reddet. Sabit token girdisinde ilk logits ve top-k sonuçlarını llama.cpp ile karşılaştır.

## C1.1–C1.5 · [Hesaplama backend’leri](../../benchmarks/inference/c1/backends.md)

- [x] **C1.1 · Ortak arayüz** — F32 projeksiyonları için şekil, sonlu değer ve çıktı uzunluğu kontrollerini ortaklaştır. CPU referansını koru.
- [x] **C1.2 · CUDA** — Linux x86-64 üzerinde NVIDIA sürücüsüyle C1 matris çarpımlarını çalıştır. Cihaz seçimini ve sonuçları doğrula.
- [ ] **C1.3 · Vulkan** — Linux AMD ve NVIDIA doğrulandı. Android ARM64 derlemesini fiziksel cihazda aynı referans girdileriyle sına.
- [x] **C1.4 · Keşif ve CPU’ya dönüş** — Otomatik seçimde GPU’yu küçük bir hesapla sına. Hata durumunda isteği baştan CPU’da yürüt. Açıkça seçilen cihazın hatasını kullanıcıya ilet.
- [ ] **C1.5 · Doğruluk ve maliyet** — Linux CPU, CUDA ve Vulkan ölçümlerine fiziksel Android CPU/Vulkan karşılaştırmasını ekle. Kopyalar dahil gecikmeyi ölç. NPU [P1](P1.md) kapsamında kalır.

## C2 · [Yerel token üretimi](../../benchmarks/inference/c2/README.md)

- [x] **C2 · KV cache management** — `crates/inference` içinde prefill ve tek token decode uygula. Katman, KV head, konum ve dtype üzerinden belleği önceden hesapla. Önbellekli decode sonucunu aynı dizinin baştan hesaplanmasıyla karşılaştır. Bağlam sınırında ve iptalde rezervasyonları geri ver.
- [x] **C2 · Token sampling** — Greedy ve sabit tohumlu örnekleme ekle. Tokenizer dönüşümünü, özel token'ları, EOS ve üretim sınırını test et. Aynı koşullarda deterministik diziyi tekrar üret.

C1.3 ve C1.5 fiziksel kabulü ertelendi. Yerel C2 ve C3 çalışmaları bu testlerden bağımsız ilerler. C2, KV alanını ana bellekte tutar ve backend değişirse isteği yeniden başlatır. Sunucudan söz ederken “C2 sunucusu” kullanılır.

## Dağıtık yürütme · C3–C5

- [x] **C3 · Model weight sharding** — [Yerel süreç testi](../../benchmarks/inference/c3/README.md) 2–4 rank üzerinde sürümlü manifesti, ağırlık bütçelerini ve bütünlük kontrollerini doğruladı. Tekrarda 0 B ağırlık taşındı. Worker servisi ve fiziksel dağıtım açık.
- [x] **C4 · Tensor Parallelism** — [Linux süreç deneyinde](../../benchmarks/inference/c4/README.md) 2, 3 ve 4 rank kendi parçalarını yükledi. Ağırlık, KV, aktivasyon, çalışma alanı ve ağ rezervasyonları toplamı yükleme öncesinde denetlendi. PC ve Android kabulü ertelendi.
- [x] **C4 · Distributed attention ve MLP** — Her katmanda iki QUIC All-Reduce ile attention ve MLP katkıları birleştirildi. 12 koşuda ara sonuçlar ve son logits tek CPU referansıyla karşılaştırıldı.

- [x] **C5 · Dağıtık token döngüsü** — [Linux süreç testi](../../benchmarks/inference/c5/README.md) 2–4 rank üzerinde merkezi seçim, KV konum onayı, EOS, üretim sınırları ve tek CPU eşleşmesini doğruladı. Merkez ve eş kaybında grup durdu. Yeni koşu boş KV ile başladı.

**Sayısal kabul** — Her dtype için toleransı testten önce referans örnekleriyle sabitle. Katman çıktılarında ve logits değerlerinde boyut farkını, NaN ve sonsuz değerleri hata say. İlk ayrışan katmanı, token konumunu ve en büyük hatayı raporla.

## Kullanıcıya yanıt ve karşılaştırma · C6–C7

- [x] **C6 · Streaming response** — [Yerel C2 deneyi](../../benchmarks/inference/c6/README.md) üç Linux CPU süreciyle greedy akış eşitliğini, istemci ayrıldığında iptali ve rank kaybında hatayı doğruladı. Web ve Flutter yalnızca worker yönetimine ayrıldı.
- [x] **C6 · Yerel API** — Model listesi, Chat Completions ve Messages metin alt kümesi, token sayımı ve ayrı API anahtarı doğrulandı. Kayıtlı worker’lara model dağıtımı, araç çağrıları ve agy / Claude Code uçtan uca kabulü açık.
- [ ] **C7 · Local ve distributed benchmark karşılaştırması** — `benchmarks/inference` içinde aynı model, prompt, bağlam, seed ve çıktı uzunluğuyla PC ve dağıtık koşuları dönüşümlü çalıştır. Soğuk yüklemeyi sıcak üretimden ayır.

| API deneyi | Beklenen davranış |
|---|---|
| `GET /v1/models` | Yalnız hazır modeller listelenir. |
| `POST /v1/chat/completions` | `model`, `messages`, `max_tokens`, `temperature` ve `stream` desteklenir. Normal sonuç `choices[].message.content` içinde döner. |
| `stream=true` | SSE içinde `choices[].delta.content`, bitiş nedeni ve başarılı kapanışta `[DONE]` gelir. |
| Yetkisiz istek, bilinmeyen model, desteklenmeyen alan, kopma | Açık hata üret. Başarısız akışı tamamlanmış yanıt olarak kaydetme. |

**C7 çıktısı** — İlk token süresi, prefill ve decode token/s, token aralığı p95, tepe bellek, ağ trafiği ve hata oranını aynı tabloda ver. Hız artışı için iki tarafta da çalışan aynı modeli kullan. Yalnız dağıtık düzende belleğe sığan bir modeli kapasite kazanımı olarak raporla.
