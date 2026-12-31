# P1 — Asynchronous Heterogeneous Runtime


## C0–C14 · Kalıcı hesaplama ve bellek

Öncelik tek istekte token başına hesaplama maliyetini azaltmaktır. CPU hesaplaması native süreçte, CUDA ve Vulkan çekirdekleri GPU’da yürütülür. C0 envanteri işletim sistemi ve sürücüye geçişleri, GPU ile CPU arasındaki aktarımları, tahsisleri ve bağımlılık beklemelerini ayrı izler. Geliştirme doğrulaması bilinen token dizileri, iptal, yeniden kullanım ve kaynak sahipliğini kapsar.

| Aşama | Tasarım ve uygulama | Kabul |
| --- | --- | --- |
| C0 | CPU için attention çalışma belleği, RMSNorm, projeksiyon ve SwiGLU. CUDA için eşleme, geçici çıktı, launch ve bekleme. Vulkan için komut kodlama, KV tablo güncelleme, map ve tamamlanma. Ortak DAG için kuyruk, tahsis ve uyandırma. | [Operatör profili](../../crates/inference/examples/stage/capture.rs) host kopyasını, haritalanan baytları ve GPU beklemesini ayrı gösterir. |
| C1 | [Stage](../../crates/inference/examples/stage/main.rs) model yüklemesinden sonra kalıcı CPU ve GPU gönderim işçilerini açar. Bağımsız logits aynı işçileri kullanır. | İkinci istek yeni hesaplama işçisi kurmadan yürür. |
| C2 | [CPU çalışma belleği](../../crates/inference/examples/stage/math.rs) attention skorlarını, birleştirilmiş head çıktısını, RMSNorm ve SwiGLU yuvalarını yeniden kullanır. | Bağlam uzarken skor uzunluğu değişir ve eski değerler yeni hesaba karışmaz. |
| C3 | [DAG](../../crates/inference/examples/stage/dag.rs) bağımlılık sayaçlarını ve hazır düğüm kuyruğunu, stage aktarım satırlarını tekrar kullanır. Uçuşta bağımlılık başına sabit yuva kullanılır. | Tahsis daraltması yürütme ve scratch yolunu kapsar. Dönen projeksiyonlar, istek ve yanıt sahipliği, bazı GPU kayıtları ve ölçüm çıktıları kendi belleklerini kullanır. |
| C4 | [CUDA staging](../../backends/cuda/src/driver/mapped.rs) sabit adresli eşlenmiş giriş, yardımcı giriş ve çıkış belleğini aygıt açılışında ayırır. | Her çağrı aynı belleği kullanır. Eşleme alınamazsa kalıcı aygıt tamponlarıyla aktarım devam eder. Host staging kopyaları rapora yazılır. |
| C5 | CUDA gate/up ve down ara sonucu aygıt belleğinde kalır. Vulkan uyumlu katmanlar, KV ve tensor aktivasyon zincirini sürdürür. | Ara FFN sonucu host belleğine alınmaz. CUDA attention’ın genel amaçlı host yolu korunur. |
| C6 | CUDA 12 ve üstünde sabit adresli FFN zincirleri ilk uygun çağrıda yakalanır. Önbellek 512 kayıtla sınırlıdır. | Sonraki girdide aynı grafik yeni değerleri üretir. Profilli çağrı iki çekirdeği ayrı ölçer. Grafik desteği yoksa doğrudan launch kullanılır. |
| C7 | [Vulkan attention](../../backends/vulkan/src/attention.rs) KV bağları ve sabit metadata’yı tekrar kullanır. İlk 16 konumdan sonra position ve yeni fiziksel sayfa girdisi güncellenir. | Kuyruk sırası ve rollback doğrulanır. wgpu gönderimi için komut kodlayıcı her submission’da yeniden oluşturulur. |
| C8 | DAG hesaplama, kabul, reduction ve logits için önceden ayrılmış türlendirilmiş görev ve sonuç yuvalarını kullanır. | Kuyruk doluyken yeni yuva açılmaz. İptal edilmiş çalışan iş yuvası tamamlanana kadar ayrılmış kalır. |
| C9 | Tek DAG sahibi bağımlılık sayaçlarını günceller. İşçi tamamlanmaları sabit yuvalardan atomik uyandırma ile yayınlanır. | Yalnız tüm önkoşulları biten düğüm yürür. Ağ sırası ve aynı sequence’in KV sırası korunur. |
| C10 | CUDA stream genelinde beklemek yerine yeniden kullanılan iş bitiş olayını bekler. [Vulkan](../../backends/vulkan/src/pool.rs) tamamlanma hazırsa ikinci sürücü beklemesini atlar. | CPU koordinatörü hesaplama sonucu beklerken başka hazır bağımlılıkları ve soketleri işler. DMA ve GPU sahipliği gerçek tamamlanmaya kadar sürer. |
| C11 | Sürekli iş gelen işçiler uygun masaüstü ortamında kısa süre yoklama yapar, ardından kuyruğa uyur. [Android affinity](../../crates/inference/examples/stage/affinity.rs) izinli çekirdek maskesini ve kapasiteyi kullanır. | Android’de aktif yoklama kapalıdır. Çekirdek kapasitesi veya izin bilinmiyorsa maskeye müdahale edilmez. |
| C12 | CPU gate/up projeksiyonları satır bazında SwiGLU ara çıktısına birleştirilir. CUDA ve Vulkan FFN zinciri ayrı host gidiş gelişleri olmadan yürür. | Karışık dense ve quantized satırlar aynı çarpım sırasını korur. |
| C13 | [Termal örnekleme](../../crates/inference/examples/stage/thermal.rs) kalıcı işçi ile yürür. Android OS termal durumu güncel ve normalse uygun işçiler hızlı çekirdekleri seçer. | Isı yükseldiğinde veya veri eskidiğinde sonraki işte ilk maske geri yüklenir. İstekler arası yerleşim politikası mevcut termal raporu kullanır. |
| C14 | CPU aktivasyonu [TCP](../../crates/transport/src/matrix.rs) yazımına ödünç verilir ve aynı satır tekrar kullanılabilir. GPU lease’i yazım sonuna kadar yaşar. Reduction RX ve TX bağımsız ilerler. | Başarısız veya iptal edilmiş aktarım kısmi sonucu yayınlamaz. |

GPU Graph, eşleme ve affinity donanıma ve sürücüye bağlıdır. Android cihaz üstü termal ve AHardwareBuffer kontrolleri fiziksel cihaz gerektirir. Tamamen tahsissiz decode ve tüm backend’lerde GPU üzerinde eksiksiz decoder residency, ayrı kabul koşullarıdır.

### C3, C5, C11 ve C14 · Uzatma işi

Bu tur, kalıcı hesaplama ve bellek yollarının kalan maliyetlerini kapatır. Yüzde 30 ek ilerleme isteğini yeni bir uygulama paketi olarak ele alıyoruz. Genel kabul tablosunun yüzdesi, çalıştırılmayan deneylerden kredi almaz.

- [x] Katman ve projeksiyon anahtarlarını yüklemede hazırla.
- [x] Host projeksiyonlarına çağıranın sağladığı çıktı tamponunu ekle. Seri RMSNorm ve eşli başlık normalizasyonunu aynı tahsisleri kullanacak şekilde düzenle.
- [x] Q, K, V ve birleşik QKV çalışma belleğini işçi başına yeniden kullan.
- [x] Attention için RoPE katsayılarını ve skor ölçeğini hazırla.
- [x] CPU başlık seçiminde logits vektörü oluşturmadan kazananı hesapla.
- [x] CUDA başlığında dense ve paketli ağırlıkların logits değerlerini aygıtta tut ve yalnız kazananı oku.
- [x] Dilimlenmiş başlıkta adayları küçükten büyüğe sırayla birleştir ve eşitlikte küçük kimliği koru.
- [x] Android’de kalıcı işçileri farklı yüksek kapasiteli çekirdeklere dağıt ve termal baskıda izin maskesini geri yükle.
- [x] Pipeline’ın seri yolunda CPU satırını son TCP yazımına kadar elde tut ve sonraki konumda yeniden kullan.
- [x] Uygulama durumunu ve kalan fiziksel kabul koşullarını kaydet. Değişiklikleri commit’le.

**Uygulama kaydı** — CPU başlığı ve GPU dilimleri kazananı [stage](../../crates/inference/examples/stage/math.rs) içinde aynı kimlik sırasıyla seçer. [CUDA PTX](../../backends/cuda/src/select.ptx) normal ve paketli projeksiyonlar için sekiz baytlık aday döndürür. CUDA attention için GPU yerleşimi aşağıdaki aşamada uygulandı. Vulkan dense başlık dilimlerinde aygıt içi seçim yoksa bir seferde tek dilim okunur. [Android işçi maskeleri](../../crates/inference/examples/stage/affinity.rs) soğuk durumda çekirdek başına bir öncelik kullanır. Seri pipeline [aynı aktivasyon satırını](../../crates/inference/examples/stage/main.rs) alım ve gönderimde kullanır.

Bu turda işlevsel test ve benchmark çalıştırılmadı. Yeni CUDA seçiminin ve Android çekirdek dağılımının fiziksel kabulü ile tüm decode yolunun tahsissiz olması genel kabul tablosunda açık kalır.

### CUDA attention, KV ve decode belleği

- [x] CUDA Q/K/V projeksiyonlarını, RoPE, attention skoru, softmax, V toplamı ve çıkış projeksiyonunu aynı aygıt akışında çalıştır.
- [x] CUDA KV ve sayfa tablolarını model yüklemesinde ayır. Dizileri kabul sırasında rezerve et ve iptal veya bitişte iade et.
- [x] Tek parça ve dilimlenmiş dense/packed ağırlıkları aynı CUDA attention yolunda işle.
- [x] CUDA attention sonucunu çağıranın tekrar kullanılan tamponuna yaz. CPU’ya çıkan sınırı ve sayfa sahipliğini açıkça tanımla.
- [x] Decode sırasında token dizisi büyümesini, pencere ve hazır iş tamponlarını, seri hesaplama çıktılarını ve ağ için geçici matris tahsislerini normal CPU ve CUDA yolundan kaldır.
- [x] Linux ve Android derlemelerini yap. Uygulama kapsamını kaydet ve değişiklikleri commit’le.

[CUDA attention](../../backends/cuda/src/driver/attention.rs) yerel rank katmanları için KV arena, skor belleği ve sıra tablolarını model yüklerken ayırır. Fiziksel sayfalar dizi kabulünde rezerve edilir. Her katman aynı sayfa kimliklerini kendi KV bölgesinde kullanır. Bir dizi tamamlanınca veya iptal edilince sayfa kimlikleri geri verilir. Spekülatif geri almada konum denetimi korunur ve sonraki geçerli token aynı konumu üzerine yazar.

Q/K/V, RoPE, çoklu sorgu başlıkları, softmax, V karışımı ve çıkış projeksiyonu GPU üzerinde kalır. Stage’e yalnız tamamlanmış çıkış satırı gelir. Host artık değer ekleme, FFN girdisi veya TCP aktarımı bu sınırı kullanabilir. CUDA attention, KV rezervasyonu veya yerleşik ağırlık bağları hazırlanamıyorsa hata verir. Canlı KV host yoluna geçmez.

Normal decode’da token kapasitesi kabul sırasında ayrılır. Attention ve FFN sonuçları, CUDA kernel parametreleri, CPU KV sayfaları, pencere onayları, tensor toplamı ve termal gözlemler sınırları belirli tamponları kullanır. İşlevsel doğrulama bu turda çalıştırılmadı. Vulkan sürücüsünün asenkron teslim nesneleri, TLS iç tahsisleri ve isteğe bağlı izleme günlükleri proje çapında sıfır tahsis kabulünün dışında kalmaya devam eder.

[CUDA attention kaynağı](../../backends/cuda/src/attention.cu), NVRTC 12.4 ile `--gpu-architecture=compute_52 --std=c++17 --fmad=false` kullanılarak [PTX çıktısına](../../backends/cuda/src/attention.ptx) dönüştürüldü. Linux ve Android ARM64 stage derlenir. Fiziksel CUDA doğruluğu ve performans kabulü açıktır.

### CUDA katman zinciri

- [x] CUDA decoder için yerleşik embedding, norm ağırlıkları ve yeniden kullanılan çalışma alanlarını hazırla.
- [x] Attention ve KV yolunu GPU üzerinde residual, RMSNorm, SwiGLU ve FFN çıkışına bağla.
- [x] Tek cihazda GPU’dan token kimliğini al. Pipeline’da CPU’ya yalnız ağdan gönderilecek aktivasyonu al.
- [x] Seri ve DAG yürütmesini bağla. KV konumu ancak GPU tamamlandıktan sonra ilerlesin.
- [x] Linux ve Android derlemesini, CUDA PTX’i ve commit kapsamını kontrol et.

Tek CUDA cihazında embedding, attention ve KV, iki residual toplamı, RMSNorm, SwiGLU, FFN ve vocab seçimi aynı GPU akışında yürür. Ara aktivasyonlar GPU çalışma tamponlarında kalır. Prefill sırasında sonuç gerekmiyorsa geri okuma yapılmaz. Tahminde CPU'ya dört baytlık token kimliği döner. Ağlı layer pipeline kendi katmanlarını GPU'da bitirir ve yalnız rank sınırında aktivasyon çıkarır. Ayrık vocab başlığı, uzaktaki adayla karşılaştırmak için yerel skorunu da döndürür. [CUDA decoder](../../backends/cuda/src/driver/decoder.rs) · [Stage yürütmesi](../../crates/inference/examples/stage/dag.rs)

Bağımsız diziler pencereye gruplanır. Aynı dizinin ardışık prefill konumlarında KV sahipliği önceki decoder tamamlandıktan sonra alınır. CUDA tensor ve hibrit planların katman içi collective akışları önceki operatör yolunu kullanır. Yeni zincir bu planları kapsamaz.

[CUDA çekirdek kaynağı](../../backends/cuda/src/decoder.cu), NVRTC 12.4 ile `--gpu-architecture=compute_52 --std=c++17 --fmad=false` kullanılarak [PTX'e](../../backends/cuda/src/decoder.ptx) çevrildi. Linux ve Android ARM64 stage derlemeleri ve Clippy geçti. İşlevsel doğruluk ve token/s kazanımı cihazda henüz ölçülmedi.

## T0–T10 · TCP ve USB geçişi

Tek isteğin kesinleşen token/s değeri önceliklidir. [Çalıştırma ve kabul koşulları](../tcp-usb.md) bu geçişteki destek sınırlarını açıklar. Geçiş öncesi çalışma ağacı `2edf7b9329cf1af5580737972dad89505322e35a` tabanlıydı ve kaydedilmemiş değişiklikler içeriyordu. Bu kimlik tek başına bir performans referansı sağlamaz.

| İş | Uygulama | Kontrol |
| --- | --- | --- |
| T0 | [Kayıt karşılaştırması](../../theta_model/transport_metrics.py) | Aynı yük ve rota, eksik veri, örtüşen bekleme |
| T1 | [USB yolları ve aktarıcı](../../theta_model/usb.py), [bağımsız telefon paketleri](../../theta_model/pair.py) | Birden çok adres, ters rota, yalnız aktarım yapan PC |
| T2–T3 | [TCP ve mTLS](../../crates/transport/src/tcp.rs) | Her iki bağlantıda kimlik, sürüm, sıra ve uzunluk |
| T4–T5 | [Matris ve eşlenmiş tamponlar](../../crates/transport/src/matrix.rs) | Dilimli yazım, yerinde alım, CPU, CUDA ve Vulkan |
| T6 | [Toplama](../../crates/transport/src/collective.rs) | Çift yönlü iki rank, üç ve dört rankta FP32 yıldız, pencere onayı |
| T7 | [Yerleşim](../../theta_model/placement.py) | Cihaz ve oran kısıtları, bellek ve taşıma maliyeti |
| T8 | [Kurtarma](../../theta_model/recovery.py) | Yeni oturumda onaylı önekten tekrar hesaplama |
| T9–T10 | [Taşıma testleri](../../crates/transport/src/tests.rs), [yerel süreç testleri](../../tests/test_tcp.py) | Önceki protokolü kaldır, geçersiz oturumu reddet, donanım sonuçlarını ayır |

[Genel P1 planı](P1.md) · [P0-C çıkarım motoru](P0-C.md) · [Çalıştırma kılavuzu](../quick-start.md) · [Karar kayıtları](../adr/README.md)

**Durum** — Vulkan için DAG üzerinde karışık kuantizasyonlu kalıcı aktivasyon zinciri, dört yuvalı paylaşım ve Android donanım tamponları koşullu olarak kullanılabiliyor. Bu belgede sıfır kopya için kullanılan P0–P2 adları geliştirme adımlarını belirtir. Yol haritasındaki renkler önceliği gösterir. İşlevsel doğrulama ile [performans kabulü](../quick-start.md#ahtp-ölçümleri) ayrı izlenir.

**Güncel tasarım** — [K grubunda](#13-k--iki-android-cihazda-asenkron-tensor-paralelliği) iki telefonda asimetrik FFN, GPU toplama, asenkron aktarım ve doğrulanabilir sıfır kopya hedefleniyor. NPU henüz etkin değil.

**Fiziksel doğrulama** — [USB-C üzerinden iki GPU](#usb-c-ile-iki-gpu) ile H5 adaptif aktarım, H6 kablolu rota ve J11 GPU toplaması birlikte çalıştı. TinyLlama için yerel attention, konum başına karşılıklı toplama sayısını 44'ten 22'ye düşürdü. Token seçimi ve onay trafiği ayrıca sürüyor.

**Yerleşim kararı** — Tek cihaza sığan TinyLlama için tek telefon ve tek PC GPU sonuçlarını ayrı referanslar olarak tut. İkinci cihazı aynı isteğe eklemek için aynı modelde token aralığının kısaldığını doğrula. Bağımsız isteklerde toplam hızı ve büyük modellerde kapasiteyi ayrı değerlendir.

| Kullanım | İyileştirilecek ölçü | Korunacak sınır |
| --- | --- | --- |
| Etkileşimli CLI | İlk token süresi (TTFT), p50 ve p95 token aralığı | Doğruluk, p99, cihaz belleği |
| Eşzamanlı API istekleri | Ortak zaman aralığında toplam token/s | Kısa isteklerin bitiş süresi ve en uzun kuyruk beklemesi |
| Büyük model | Çalıştırılabilen model ve bağlam boyutu | Bellek bütçesi, kararlılık, kabul edilebilir gecikme |
| Uzun oturum | Isınma sonrasındaki sürekli üretim hızı | Termal sınırlar, ölçülebiliyorsa joule/token |

**Kapsam** — İlk 65 iş, K grubundaki yedi iş ve [EXO incelemesinden](#exo-incelemesi) gelen beş iş önceki 77 kaydı oluşturur. [M grubunun](#14-m--düşük-gecikmeli-iletişim-ve-senkronizasyon) 14 maddesinden beşi yeni, dokuzu mevcut işlerin kapsamındadır. Toplam 82 bağımsız kabul kaydı vardır.

## Apple Silicon ve Thunderbolt kümesi

[Apple Silicon ve Thunderbolt uygulama planı](P1-APPLE.md), M12/J16 kapsamını iki Mac Studio için genişletir. Başlangıç sırası native Metal, iki Mac üzerinde Thunderbolt IP/TCP ve ardından doğrulanmış Thunderbolt 5 RDMA’dır. Core ML üzerinden Neural Engine ayrı bir backend olarak değerlendirilir. Ortak Metal/RDMA tamponu kabul edilmeden uçtan uca kopyasızlık tamamlandı sayılmaz.

Apple işi AP1–AP12 olarak ayrı izlenir. Aşağıdaki tarihsel durum sayımı değişmez. Mevcut Linux ve Android sırası korunur.

## İlerleme ve açık işler

Bu sayım çalışma ağacındaki uygulama ve test kapsamına dayanır. Ana yolun çalıştığını kodla birlikte test veya cihaz kaydı da gösteriyorsa işi **İşlevsel** olarak sınıflandırdık. Temel bileşeni bulunan ancak kapsamı ya da doğrulaması eksik işleri **Kısmi**, doğrudan uygulama veya hedef deney için kanıt bulamadığımız işleri **Bekliyor** olarak işaretledik. Her kabul kaydı bir kez sayılır. M tablosunda başka bir kayda bağlanan satırlar o kaydın durumunu izler. Kısmi işlere yüzdelik kredi verilmez. İşlevsel payın paydasında 81 aktif kayıt vardır. Tarihsel M1 toplam kayıt sayısında tutulur. Süre, efor ve performans kabulü bu oranlardan çıkarılamaz. Öncelik renkleri durumdan bağımsızdır.

| Kapsam | İşlevsel | Kısmi | Bekliyor | Tarihsel | Açık toplam | İşlevsel pay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A–J (70) | 27 | 33 | 10 | 0 | 43 | %38,6 |
| K grubu (7) | 0 | 2 | 5 | 0 | 7 | %0,0 |
| M grubunun bağımsız işleri (5) | 1 | 0 | 3 | 1 | 3 | %25,0 |
| Tüm plan (82) | 28 | 35 | 18 | 1 | 53 | %34,6 |

| Alan | Kanıt ve en önemli açık |
| --- | --- |
| A–B | [İz analizi](../../tests/test_ahtp.py) ve [dilim planlama](../../theta_model/plan.py) var. [Yerleşim testleri](../../tests/test_placement.py) seçim kaybını, eş elemeyi ve geri dönüşü kapsar. İki telefonun fiziksel ölçümleri açık. |
| C–E | [DAG](../../crates/inference/examples/stage/dag.rs), [taşıma](../../crates/transport/src/matrix.rs) ve [entegrasyon testleri](../../tests/test_native_model.py) hazır iş, pencere onayı, seçim ve batch yollarını kapsar. C4–C5 performans kabulü, kopma sonrası teslim ve KV parçalanması açık. |
| F | F1 varsayılan kapalı. F1–F3 beklemede. F4 kapsamında yalnız M11’in taslak model ve toplu doğrulama işi aktif sıraya alındı. |
| G–H | [Vulkan testleri](../../backends/vulkan/src/attention.rs) ve [USB rota denetimleri](../../tests/test_usb.py) mevcut. İki rank [SUM sözleşmesi](../../crates/transport/src/collective.rs) yerel olarak doğrulandı. Uzun bağlam, algoritma ve fiziksel ağ karşılaştırmaları açık. |
| I–J | [Paketli projeksiyonlar](../../backends/vulkan/src/packed.wgsl), [sayfalı KV](../../backends/vulkan/src/pages.rs) ve [Android bütçe testleri](../../apps/mobile/test/MemoryLedgerTest.kt) mevcut. Aşama geçişi, ortak tahsis, kopya dökümü ve cihazda baskı deneyi açık. |
| K | K1 blok paylaşımını B grubundan devralır. K2 erken RX ile başladı. GPU–NPU ortak bellek, NPU yürütmesi ve iki telefon kabulü henüz yok. |

**Önceki sayımla karşılaştırma** — M2'nin TCP/mTLS yolu işlevsel. M1’in eski QUIC yolu kaldırıldı. C2 üzerinden Thunderbolt RDMA kodlandı. J16’da fiziksel donanım doğrulaması ve GPUDirect deneyleri açık. [Apple kabul listesi](P1-APPLE-TODO.md)

**Ölçüm ayrımı** — `head` sonucunu tam tensor performansı olarak kullanma. `layers` ile çoklu istek toplamını tek dizi decode hızıyla kıyaslama. Yeni komut gruplamasının etkisini ayırmak için aynı derlemenin tek cihaz yolunu kullan. Kayıtlar depo dışında tutulur.

### Özel KV öneki ve TCP collective doğrulaması

- **E5–E6.** `theta model run --backends cpu --prefix-cache --repeat N` aynı özel stage sürecinde bir önceki istemin KV önekini tutar. Tam ve kısmi önek eşleşmelerinde son istem konumu normal şekilde hesaplanır. Paylaşılan token sayfaları değişmez. Farklı dallar yeni sayfalara yazar ve yalnız son referans bırakıldığında sayfa havuza döner. Bellek baskısında saklanan önek bırakılır. Soğuk ve sıcak isteklerin tokenları, isabet uzunluğu ve yeni süreçte isabet olmaması test edildi. GPU KV ve API yetki alanları için kabul açık. [Stage doğruluk testi](../../tests/test_native_model.py)
- **H2–H4 ve H8.** `--tensor --window 1 --collective ring|tree|recursive` FP32 TCP/mTLS toplamasını seçer. Ring, eşit olmayan dilimler için ReduceScatter ve AllGather çalıştırır. Recursive doubling üç rankta ring’e döner. Tasarlanan algoritmalar iki, üç ve dört rankta yerel mTLS ile doğrulandı. İki CPU rank’ta model tokenları mevcut doğrudan toplamayla eşleşti. `--collective auto` güncel yönlü rota gözlemlerinden tahmin çıkarır. Fiziksel bağlantıda gecikme, trafik ve en hızlı algoritma karşılaştırması açık. [Toplama ve mTLS testleri](../../crates/transport/src/collective.rs)
- **Açık kabul.** C4/C5 ve E3 için aynı yükte örtüşme, hata ve gecikme ölçümleri, E2 ve J4/J5/J7/J14 için GPU ve Android bellek sahipliği ile fiziksel baskı testleri, I5–I7 için fiziksel cihazlara KV devri, otomatik yerleşim ve performans karşılaştırması, K4–K7 için iki fiziksel Android cihazda QNN/NPU kabulü sürüyor.

### Tensor Parallelism ile sequence-parallel prefill

- **TP2 prefill.** İki rank, prefill token satırlarını ardışık dilimler olarak paylaşır. RMSNorm ve residual her satırın sahibinde çalışır. QKV/attention ve FFN projeksiyonlarından önce AllGather normalleştirilmiş satırları iki ranka toplar. Projeksiyonlardan sonra ReduceScatter kısmi katkıları doğru satır sahiplerine döndürür. KV, her rankın attention head diliminde kalır. Tek konumlu prefill ve decode mevcut TP yolunu kullanır. [Theta stage uygulaması](../../crates/inference/examples/stage/sequence.rs)
- **Düşük bitli taşıma.** `--activation int8` ve `--activation int4` ReduceScatter katkılarını Theta’nın TCP/mTLS taşımasında blok başına bir FP32 ölçekle kodlar. INT4 iki işaretli değeri bir bayta paketler. `q4` aynı INT4 iletişim biçiminin takma adıdır. Toplama FP32’de yapılır ve AllGather sahibinin sonucunu FP32 olarak taşır. Aynı kodlama `--collective ring --window 1` için de seçilebilir. [Theta iletişim kodlayıcısı](../../crates/transport/src/activation.rs)
- **GPU.** `theta model run MODEL.gguf --prompt "Once upon a time" --ranks 2 --backends vulkan:0,vulkan:1 --tensor --tensor-sync full --sequence-parallel --window 4 --activation int8`. Pencere 2 veya 4 seçilebilir. Varsayılan iletişim FP32’dir. Her rank kendi attention KV geçmişini ve projeksiyonlarını yürütür. Uyumlu INT8 prefill pencereleri aşağıdaki GPU yolunu kullanır. Bu yol istek başına tek dizi kabul eder.
- **Gerçek GGUF doğrulaması.** `stories15M.gguf` (TinyStories 15M, F32 ağırlık) ile AMD Radeon Graphics ve NVIDIA GeForce GTX 1650 üzerinde iki istemden altışar token üretildi. Çift Vulkan ve AMD Vulkan + NVIDIA CUDA yerleşimlerinde FP32, INT8 ve INT4 sonuçları aynı iletişim biçimindeki CPU TP2 ile eşleşti. FP32 ve INT8 ayrıca doğrudan FP32 TP referansıyla eşleşti. INT4 iki istemde de FP32’den farklı tokenlar üretti. İlk istemde rank başına aktivasyon yükü FP32’de 248.832, INT8’de 124.848 ve INT4’te 104.112 bayttı. Bunlar işlevsel testte kaydedilen protokol yükü sayaçlarıdır. [Model testi](../../tests/test_native_model.py)
- **Apple Neural Engine.** `theta model prepare-ane MODEL.gguf BUNDLE0 --tensor-rank 0 --layer 0` ve aynı komutun `--tensor-rank 1` ile ikinci dizine çıktısı, iki rank’ın FFN ağırlıklarını ayrı Core ML paketlerine dönüştürür. Özel bölme kullanılıyorsa çalıştırmadaki `--tensor-percent` ve `--ffn-blocks` değerleri dışa aktarıma da verilir. Çalıştırmada `--backends metal --ane-tensor-bundles BUNDLE0 BUNDLE1` seçilir. Her rank kendi paketini rank numarası ve ağırlık özetiyle doğrular. Core ML planı projeksiyonlar için ANE’yi seçtiğinde seçili FFN katmanlarının kısmi çıktıları aynı INT8/INT4 taşıma yoluna girer. Attention ve KV Metal rank’ında kalır. İki paket gerçek TinyStories GGUF’tan dışa aktarılıp sözleşmeleri kontrol edildi. Fiziksel ANE yürütmesi ve Android QNN kabulü açık. [Paket testi](../../tests/test_ane_layer.py)
- **Regresyon kapsamı.** Sentetik CPU GGUF testinde FP32, INT8 ve INT4/Q4 tokenları doğrudan TP referansıyla eşleşti. Üç ranklı ring testinde düzensiz dilimlerin sonuçları tüm rank’larda eşleşti ve FP32 referansına göre sayısal hata sınırları kontrol edildi. [Ring testi](../../crates/transport/src/collective.rs)

#### Eşlenmiş FFN çıkışı ve zero-copy kabulü

- Uyumlu paketli FFN katmanları prefill penceresindeki satırları tek GPU gönderiminde çalıştırır. ReduceScatter eşlenmiş GPU çıkışına doğrudan bakar. Çıkışın ayrı bir FP32 host vektörüne kopyalanması kaldırıldı. Satır sahibi, yerel ve uzak katkıları kendi residual tamponuna doğrudan ekler. Desteklenmeyen ağırlık biçimleri mevcut satır yolunu kullanır.
- `sequence_parallel_ffn_batches` gönderimleri, `sequence_parallel_ffn_batched_rows` bu gönderimlerde hesaplanan satırları ve `sequence_parallel_ffn_mapped_bytes` ReduceScatter tarafından eşlenmiş GPU tamponundan okunan FP32 çıktı baytlarını sayar. Bu sayaçlar GPU gönderim sayısını doğrular. İşletim sistemi context switch sayısı ve sürücü içi kopyalar için fiziksel iz gerekir.
- **İşlevsel doğrulama.** TinyLlama 1.1B Chat Q4_K_M ile fiziksel AMD ve NVIDIA Vulkan rank’ları, iki istemde altışar token için INT8 kullanan CPU TP2 referansıyla eşleşti. Her iki rank’ta da her FFN batch’i en az iki satır işledi ve tüm batch çıktı baytları eşlenmiş GPU tamponundan tüketildi. Aynı testte INT8 iletişim sayaçları FP32 karşılığından düşük yük gösterdi. [Gerçek GGUF testi](../../tests/test_native_model.py)
- **GPU INT8 ReduceScatter.** Uyumlu Vulkan ve Metal TP2 rank’larında attention ve paketli FFN projeksiyonlarının yerel GPU dilimleri doğrudan WGSL paketleme ve toplama çekirdeklerine bağlanır. Çekirdekler birbirine ara projeksiyon vektörü veya GPU tampon kopyası üretmez. Gönderimde TCP/mTLS eşlenmiş TX yuvasının INT8 yükünü okur. Alımda doğrulanmış blok doğrudan eşlenmiş RX yuvasına yazılır. GPU gelen katkıyı açar ve yerel FP32 katkı ile residual’ı toplar. Aynı tel biçimi CPU eşlerle de uyumludur. GPU yolu için 4–2048 boyutlu, hizalı hidden genişliği, GPU reduction desteği, compute aşamasında en az altı storage tamponu ve tek bloklu INT8 taşıması gerekir. [GPU çekirdeği](../../backends/vulkan/src/sequence.wgsl)
- **Kapsam ve sayaçlar.** `sequence_parallel_int8_attention` ile `sequence_parallel_int8_ffn` her rank’ta bu GPU yolundan biten attention ve FFN collective sayılarını ayrı gösterir. Desteklenmeyen projeksiyonlar mevcut sequence yoluna döner. CPU, decode ve tek satırlı prefill yolları korunur.
- **GPU INT8 doğrulaması.** TinyLlama 1.1B Chat Q4_K_M ile Radeon ve GTX 1650 Vulkan rank’ları iki istemde altışar token üretti. Tokenlar CPU INT8 TP2 ile eşleşti. İki rank’ta da GPU attention collective sayaçları pozitiftir, tüm batched FFN collective’leri GPU INT8 yolundadır ve önceki eşlenmiş FP32 FFN çıkış sayacı sıfırdır. Metal yolu fiziksel olarak doğrulanmadı. [Gerçek GGUF testi](../../tests/test_native_model.py)
- **GPU RMSNorm, FP32 AllGather ve residual.** Tam GPU INT8 prefill pencerelerinde rank kendi token satırlarının RMSNorm’unu GPU’da çalıştırır. TCP/mTLS, FP32 yükünü eşlenmiş TX yuvasından okur ve doğrulanmış veriyi doğrudan eşlenmiş RX yuvasına yazar. Attention kendi satır aralığını doğrudan bağlar. FFN iki rank’ın yuvasını aynı çekirdeğe bağlar ve ağırlık yükünü paylaşan batched projection sırasında her satırı doğru yuvadan okur. AllGather girdisi için ayrı bir aygıt tampon kopyası yoktur. ReduceScatter sonrasında residual aynı GPU yuvasında eşleme yapılmadan bir sonraki katmana devredilir. İlk embedding yüklemesi ve logits için son tahmin satırının alınması host sınırlarıdır.
- **Doğrulama ve kapsam.** TinyLlama 1.1B Chat Q4_K_M ile iki fiziksel Vulkan rank’ı iki istemde altışar token üretti. Sonuçlar CPU INT8 TP2 referansıyla eşleşti. `sequence_parallel_gpu_gathers` ve `sequence_parallel_gpu_residual_merges` her iki rank’ta da GPU attention ve FFN collective toplamına eşitti. GPU attention için head genişliği 64 veya 128, bağlam tahsisi en çok 2048 olmalı. Pencerenin tamamı paketli FFN batch’ine ve GPU attention’a uygun olmalı. Diğer pencereler mevcut yürütme yollarını kullanır. [Gerçek GGUF testi](../../tests/test_native_model.py)
- **Doğrudan DMA uygulaması.** İki Metal rank’lı INT8 sequence TP, `--transport tb-rdma --rdma-direct` ile `tb-rdma-sequence` kipini seçer. FP32 AllGather ve INT8/FP32 ReduceScatter yükleri, başlatırken Verbs’e kaydedilen Metal ortak tahsislerinden iki yönde SEND/RECV ile taşınır. Her collective için iki rank mTLS üzerinden biçim, uzunluk, adım ve RX kredisini eşleştirir. GPU tamamlanınca TX başlar. Alıcı, Verbs tamamlanması ve yük doğrulamasından sonra aynı RX tahsisini GPU’ya verir. Tek konumlu prefill ve decode mevcut TCP yolunda kalır.
- **Kabul kapsamı.** TinyLlama 1.1B Chat Q4_K_M ile iki fiziksel Vulkan GPU’da kopyasız AllGather giriş bağlama ve GPU INT8 collective’leri çalıştı. İki istemde altışar token CPU INT8 TP2 ile eşleşti. Üç satırlı prefill parçaları düzensiz AllGather girdisini de sınadı. Taklit Verbs testi iki yönlü FP32 ve düzensiz INT8/FP32 yüklerini, kayıtlı tampon aralıklarını ve tamamlanma sayaçlarını doğruladı. Uyuşmayan adımlar DMA başlamadan reddedildi. macOS ARM64 Rust çapraz kontrolü, yerel SDK’da Verbs başlıkları olmadan geçti. Bu makinada AMD ve NVIDIA ayrı Vulkan aygıt gruplarında ve RDMA aygıtı yok. Metal üzerinde fiziksel DMA ve uçtan uca zero-copy kabulü açık.

Fiziksel kabul komutu, her iki uçta Metal ile derlenmiş stage ve etkin Thunderbolt Verbs portları gerektirir.

```sh
./theta model run MODEL.gguf --backends metal:0 --mac USER@HOST \
  --mac-stage /ABSOLUTE/PATH/model/stage --hub HUB_IPV4 --mac-ip PEER_IPV4 \
  --tensor --tensor-sync full --sequence-parallel --window 4 --activation int8 \
  --transport tb-rdma --rdma-direct --rdma-port LOCAL_PORT --rdma-port PEER_PORT
```

Her rank’ta `data_transport=tb-rdma-sequence`, sıfırdan büyük `sequence_parallel_dma_exchanges`, TX/RX Verbs tamamlanmaları ve kayıtlı `last_shared_span` aralıklarını kontrol et. Fiziksel izde GPU → Verbs → uzak GPU sırasını ve ara staging kopyalarını denetle. Aynı model ve istemi TCP INT8 referansıyla karşılaştır.

## 1. Yol haritası

🔴 P0 · Kritik yol ve doğruluk — 🟠 P1 · Altyapı hazır olduğunda — 🟡 P2 · Donanıma bağlı veya ileri araştırma

Aktif geliştirme sırasını [teslim tablosu](#15-teslim-sırası-ve-kabul-kaydı) belirler. Aynı öncelikteki işler bağımlılıklarına göre ilerler. Sıfır kopya zincirindeki P0–P2 adları ayrı bir aşamalandırmadır.

Bağımlılıklar ilk doğrulama için gereken çıktıları gösterir. Harf sırası takvim sırası değildir. Örneğin E1 için D serisinin bitmesi gerekmez.

| Aşama | Geliştirme | Öncelik | Durum | Girdi | Tamamlanma kanıtı |
| --- | --- | --- | --- | --- | --- |
| P1-A1 | Operatör seviyesinde profiling | 🔴 | Kısmi | Mevcut motor | Tek tokenın CPU, GPU ve ağ olayları eşleştirilir. İzleme ek maliyeti ölçülür |
| P1-A2 | İki Android telefonun tek cihaz referansları | 🔴 | Kısmi | A1 | Aynı model ve istemde tek cihazlar, pipeline ve iki tensor planı karşılaştırılır |
| P1-A3 | Ağ ve senkronizasyon mikro benchmarkları | 🔴 | Kısmi | A1 | Hesaplamasız aktarım ve gecikme enjeksiyonu eş beklemesini ayırır |
| P1-A4 | Kritik yol analizi | 🔴 | Kısmi | A2, A3 | Yavaş tokenı belirleyen bağımlılık, rank, katman ve açıklanamayan süre bulunur |
| P1-B1 | Attention ve FFN bağımsız sharding | 🔴 | İşlevsel | A2 | Farklı paylarda matris kapsamı, KV sahipliği ve çıktı eşleşmesi doğrulanır |
| P1-B2 | Donanım performans kalibrasyonu | 🔴 | İşlevsel | A1, A3 | Operatör, dilim genişliği, bağlam ve batch için maliyet tablosu çıkarılır |
| P1-B3 | Otomatik partition optimizer (M14) | 🔴 | İşlevsel | A4, B1, B2 | Seçilen planın tahmin hatası ve ölçülen en iyi plana göre kaybı raporlanır |
| P1-B4 | Dinamik worker grup seçimi | 🔴 | İşlevsel | B3 | Yavaş veya belleği yetersiz cihazın dışarıda bırakıldığı test edilir |
| P1-B5 | Model mimarisine özgü dilimleme | 🟡 | Bekliyor | B1, B3 | Llama referansı korunur. İkinci mimaride dilim kapsamı ve sayısal eşleşme doğrulanır. Desteksiz model yüklemeden önce reddedilir |
| P1-B6 | MoE uzman paralelliği deneyi | 🟡 | Bekliyor | B5, H1 | Yönlendirilen tokenlar özgün sıraya döner. Uzman yük farkı, ağ baytları ve birleşik çıktı tek cihazla karşılaştırılır |
| P1-C1 | DAG tabanlı execution engine | 🔴 | İşlevsel | A4 | Rastgele tamamlanma sırasında bağımlılıklar ve referans çıktılar korunur |
| P1-C2 | Asenkron compute ve network kuyrukları | 🔴 | İşlevsel | C1 | A beklerken hazır B ilerler. Kuyruk büyümesi sınırlıdır |
| P1-C3 | GPU buffer pooling ve double buffering | 🔴 | İşlevsel | A1, C1 | Uçuşta 1/2/4 işte erken tampon kullanımı ve sızıntı bulunmaz |
| P1-C4 | Communication-computation overlap | 🔴 | Kısmi | C2, C3 | Aynı iş yükünde örtüşen süre ve uçtan uca kazanç ayrı ölçülür |
| P1-C5 | Incremental reduction | 🟠 | Kısmi | C4 | Parçalı ve tam toplama için hata, mesaj sayısı ve p95 karşılaştırılır |
| P1-D1 | Distributed vocabulary projection | 🟠 | İşlevsel | B1, C1 | Yerel adaylardan global greedy kimliği ve eşit skor kararı doğrulanır |
| P1-D2 | Control Plane token selection | 🟠 | Kısmi | D1, A3 | PC ve grup koordinatörü aynı adaylarla aynı tokenı seçer. Ek tur maliyeti ölçülür |
| P1-D3 | Asenkron token onayı (M6) | 🔴 | Kısmi | C2, D2, M7 | Sonraki çerçeveye eklenen ACK ve bağımsız son onay, kayıp ve geç yanıtta sıralı tekil teslimi korur |
| P1-E1 | Continuous batching | 🔴 | İşlevsel | C1, C2 | Kısa B biter, uzun A sürerken kapasitesi C'ye geçer |
| P1-E2 | Paged KV cache | 🟠 | Kısmi | E1, C3 | Sayfa sahipliği, parçalanma ve iptal sonrası boş sayfa sayısı doğrulanır |
| P1-E3 | Chunked prefill | 🟠 | Kısmi | E1 | Uzun istem sırasında kısa isteğin TTFT ve decode p95 değerleri ölçülür |
| P1-E4 | Gerçek GPU batched execution | 🟠 | İşlevsel | E1, C3 | GPU izinde aynı çağrıda birden çok dizi işlenir. Tekil sonuçlarla eşleşir |
| P1-E5 | İstekler arasında ortak KV önbelleği | 🟠 | Kısmi | E2, E6, I1 | Aynı ve kısmen eşleşen istemlerde yeniden hesaplanan token, TTFT ve çıktı doğrulanır. Farklı yetki alanlarında isabet sıfırdır |
| P1-E6 | KV sayfalarında yazarken kopyalama | 🟠 | Kısmi | E2, J5, J13 | İki dizi ortak sayfaları değiştirmeden ayrışır. İptal, tahliye ve geç GPU olayından sonra son referans güvenle bırakılır |
| P1-F1 | Termal adaptasyon | 🟠 | Kısmi | B2, B4 | Isınma boyunca plan geçiş maliyeti ve kalıcı hız izlenir |
| P1-F2 | Çoklu hesaplama grupları | 🟠 | Kısmi | B4, E1 | Gruplar bağımsız ilerler. Bir grup arızası diğerinin KV durumunu etkilemez |
| P1-F3 | Otomatik topoloji seçimi | 🟠 | Bekliyor | A3, B4, F2 | Gecikme, kapasite ve toplam hız hedefleri için seçim gerekçeleri yeniden üretilebilir |
| P1-F4 | Taslak model ve toplu doğrulama (M11) | 🔴 | Bekliyor | E1, E4, M7 | Aynı dizide nedensel doğrulama, KV geri alma, kabul edilen token başına tur ve uçtan uca hız doğrulanır |
| P1-G1 | CPU–GPU aktarım profili | 🔴 | İşlevsel | A1 | Token ve operatör başına okuma, yazma, kopya baytı ve CPU beklemesi izde ayrılır |
| P1-G2 | GPU'da kalıcı ara aktivasyonlar | 🔴 | İşlevsel | G1, C3, J5 | Ardışık iki uyumlu operatör arasında host okuması kalmaz. Tepe bellek ve çıktı doğrulanır |
| P1-G3 | GPU'da KV cache | 🔴 | İşlevsel | G2 | KV geçmişi her adımda CPU'ya dönmez. Dizi iptalinde alan güvenle geri alınır |
| P1-G4 | GPU RoPE kernel'i | 🔴 | İşlevsel | G2 | Farklı konumlarda ve GQA dilimlerinde döndürülmüş Q/K referansla eşleşir |
| P1-G5 | GPU attention ve softmax | 🔴 | Kısmi | G3, G4 | Causal mask, GQA ve uzun bağlam sonuçları doğrulanır. Ara skorlar hosta dönmez |
| P1-G6 | GPU RMSNorm ve residual fusion | 🔴 | Kısmi | G2, G5 | Residual bir kez eklenir. Ayrı ve birleşik sürümlerde hata, süre ve ara yazımlar ölçülür |
| P1-G7 | Asenkron GPU tamamlanma bildirimleri | 🔴 | İşlevsel | G1, C2, C3 | GPU sonucu beklenirken hazır iş ve ağ olayları ilerler. İptal sonrası geç olaylar güvenle atılır |
| P1-G8 | GPU üzerinde token argmax | 🟠 | İşlevsel | G2 | Tam logits yerine kimlik ve gerekirse skor okunur. Eşitlik ve EOS davranışı korunur |
| P1-G9 | Bloklu attention ve çevrimiçi softmax | 🟠 | Bekliyor | G5, I2 | Tam skor matrisini saklamadan uzun bağlamda bellek, hata ve TTFT karşılaştırılır |
| P1-G10 | GPU komut kaynaklarının yeniden kullanımı | 🔴 | Kısmi | G7 | Komut kayıt süresi, descriptor tahsisi, submit sayısı ve p95 karşılaştırılır |
| P1-H1 | Bağımsız collective iletişim arayüzü | 🔴 | İşlevsel | A3 | Aynı toplama sözleşmesi loopback ve TCP ile doğrulanır. Mevcut iki rank yolu korunur |
| P1-H2 | Direct, Ring ve Tree karşılaştırması | 🔴 | Kısmi | H1 | Aynı yükte gecikme, trafik ve yavaş eş etkisi çıkarılır. Fiziksel ve benzetim sonuçları ayrılır |
| P1-H3 | Recursive doubling | 🟠 | İşlevsel | H2 | İkinin kuvveti olan gruplarda doğru sonuç, diğerlerinde doğrulanmış alternatif yol gösterilir |
| P1-H4 | ReduceScatter ve AllGather | 🟠 | İşlevsel | H1 | Düzensiz dilimler ve son kısmi blokta birleşik sonuç All-Reduce referansıyla karşılaştırılır |
| P1-H5 | Adaptif aktivasyon aktarımı (M10) | 🔴 | Kısmi | H1, G1 | FP32 referansına göre ağ baytı, dönüştürme süresi, sayısal hata ve token sapması raporlanır |
| P1-H6 | USB üzerinden ağ benchmarkı (M9) | 🔴 | Kısmi | A3 | Gerçek veri rotası doğrulanarak USB ağ paylaşımı ve Wi-Fi karşılaştırılır |
| P1-H7 | Ethernet worker benchmarkı | 🔴 | Bekliyor | A3 | Adaptör, bağlantı hızı ve rota kayıtlarıyla kablolu gecikme ve üretim hızı ölçülür |
| P1-H8 | Topolojiye göre collective seçimi | 🔴 | Kısmi | H2, B2 | Mesaj boyutu ve bağlantı profiline göre seçim, elle ölçülen en iyi yöntemle karşılaştırılır |
| P1-I1 | Ayrı prefill ve decode profilleri | 🔴 | İşlevsel | A1 | Kuyruk, ilk ileri geçişler, ilk seçim ve sonraki token aralıkları ayrı raporlanır |
| P1-I2 | Bağlam uzunluğu benchmark matrisi | 🔴 | Bekliyor | I1, A2 | Desteklenen her uzunlukta tüketilen giriş, çıktı sayısı, TTFT, token/s ve KV tepe belleği kaydedilir |
| P1-I3 | Prefill için GEMM optimizasyonu | 🔴 | Kısmi | I2, G2 | Aynı istemde sıralı matris-vektör çağrıları ve çok satırlı kernel karşılaştırılır |
| P1-I4 | Decode için GEMV optimizasyonu | 🔴 | Kısmi | I2, B2 | Gerçek kuantize dilimlerde satır süresi, etkin bant genişliği ve token aralığı ölçülür |
| P1-I5 | Aşamaya göre plan seçimi | 🟠 | Kısmi | I3, I4, B3 | Tek plan ve çift plan, geçiş maliyeti dahil farklı giriş ve çıktı uzunluklarında karşılaştırılır |
| P1-I6 | KV cache taşıma | 🟠 | İşlevsel | I5, G3, E2 | Kesilen aktarımda eski sahip korunur. Başarılı geçişte konum ve sonraki token referansla eşleşir |
| P1-I7 | Prefill ve decode için ayrı gruplar | 🟡 | Kısmi | I6, F2 | Taşıma, kuyruk ve ortak ağ yükü dahil toplam hız ve istek gecikmesi tek grupla kıyaslanır |
| P1-J1 | Sabit 512 MiB sınırının kaldırılması | 🔴 | Kısmi | J2, J3, J14 | Yeterli kapasitede 512 MiB üstü oturum açılır. Aşırı talep tahsisten önce gerekçeli reddedilir |
| P1-J2 | Dinamik Android bellek bütçesi | 🔴 | İşlevsel | G1 | Otomatik ve manuel kiplerde etkin sınır, güvenlik payı ve kısıtlayan kaynak görünür |
| P1-J3 | Model ve aktarım bütçelerinin ayrılması | 🔴 | İşlevsel | J2 | Model, KV, çalışma alanı ve ağ rezervasyonları tek toplam tavanı aşamaz |
| P1-J4 | Ortak bellek tahsis yöneticisi | 🔴 | Kısmi | J3 | Hizalama, alt tahsis, sahiplik ve eşzamanlı rezervasyon testleri geçer |
| P1-J5 | TensorHandle mimarisi | 🔴 | Kısmi | J4 | Operatörler tampon tutamacı devreder. Eski nesil, taşan aralık ve erken erişim reddedilir |
| P1-J6 | Kalıcı eşlenmiş tamponlar | 🔴 | Kısmi | J5, C3 | Destekli yolda her adımda yeniden eşleme gerekmez. Alternatif yol aynı sonucu üretir |
| P1-J7 | CPU–GPU paylaşımlı bellek | 🔴 | Kısmi | J6, J13 | Paylaşımlı ve kopyalı yolların doğruluğu, kopya baytı ve p95 gecikmesi karşılaştırılır |
| P1-J8 | AHardwareBuffer entegrasyonu | 🔴 | İşlevsel | J7 | Destekli cihazda Vulkan içe aktarımı, tutarlılık ve kapanış doğrulanır. Diğerlerinde geri dönüş sınanır |
| P1-J9 | Ağ serileştirme kopyalarının kaldırılması | 🔴 | İşlevsel | A3, G1 | Uyumlu little-endian yolda ara paketleme kalkar. Mevcut tel biçimi ve doğrulamalar korunur |
| P1-J10 | Kalıcı ağ TX/RX tampon havuzu (M3) | 🔴 | Kısmi | J4, J9, C3 | Sabit boyut ve eşzamanlılıkta ısınma sonrası mesaj başına yeni uygulama tamponu ayrılmaz |
| P1-J11 | GPU üzerinde doğrudan reduction | 🔴 | İşlevsel | J7, J10, G6, H1 | GPU toplaması CPU referansıyla eşleşir. Eksik veya yinelenen katkı residual'ı bozmaz |
| P1-J12 | Native Vulkan performans prototipi | 🟠 | Bekliyor | G1, J5 | wgpu ve ash ile aynı matvec ve tampon deneyinin süre, kopya ve bellek farkı raporlanır |
| P1-J13 | Asenkron bellek senkronizasyonu | 🔴 | İşlevsel | G7, J5 | GPU, CPU ve ağ tamamlanmadan yuva yeniden kullanılmaz. İptal ve geç bildirimler sınanır |
| P1-J14 | Bellek baskısı ve OOM yönetimi | 🔴 | Kısmi | J3 | Baskı altında yeni iş kabulü sınırlanır. Tahsis hatasında kısmi rezervasyonlar geri alınır |
| P1-J15 | Bellek parçalanması profili | 🟠 | Bekliyor | J4, E2 | Değişken istek yükünde ayrılmış, kullanılan, boş ve en büyük bitişik alan zaman serisi çıkarılır |
| P1-J16 | RDMA uyumlu taşıma araştırması (M12) | 🟡 | Kısmi | H1, J10, J13 | Uyumlu donanımda kayıt ve aktarım maliyeti ölçülür. Destek yoksa yetenek raporu ve TCP geri dönüş testi sunulur |
| P1-J17 | Cihazda doğrulanmış model dilimi önbelleği | 🟠 | Bekliyor | B1, J3, J14 | Aynı dilim tekrar gönderilmez. Bozuk, eksik veya farklı yerleşime ait dilim reddedilir. Soğuk ve sıcak açılış maliyetleri ayrılır |

## 2. Mevcut motor ve hedef mimari

[Planlayıcı](../../theta_model/plan.py) katmanları veya bir katmanın işini ranklar arasında böler. Rank, hesaplama grubundaki bir süreçtir. [Stage döngüsünde](../../crates/inference/examples/stage/main.rs) iki ranklı tensor planı her katmanda FFN katkılarını, attention bölündüğünde ayrıca attention katkılarını değiştirir. Pipeline bölüm sınırlarında aktivasyon gönderir. Son bölüm sonucu seçim için rank 0'a döner.

### Sıfır kopya desteği

| Aşama | Etkin olduğunda | Kalan sınır |
| --- | --- | --- |
| P0 · [Vulkan aktivasyonları](../../backends/vulkan/src/activation.rs) | Tek rank veya saf pipeline içinde yerel katmanlar boyunca aktivasyon, RMSNorm, attention, KV, residual ve FFN GPU'da kalır | Rankın tüm katmanları uyumlu olmalı. Yerel attention kullanan tek satırlı FFN tensor yolu ayrı bir kalıcı zincir kullanır. Hibrit yol kapsam dışıdır |
| P1 · [Paylaşımlı havuz](../../backends/vulkan/src/ring.rs) | Giriş embedding'i veya gelen FP32 satır doğrudan eşlenmiş yuvaya yazılabilir. Dört yuva, yuva başına en çok dört bağımsız satır | Standart eşlemede GPU kullanımı öncesi eşleme bırakılır ve sonuç tekrar eşlenir. Desteksiz cihazda kopyalı yol kalır |
| P2 · [Android](../../backends/vulkan/src/android.rs) ve [TCP](../../crates/transport/src/matrix.rs) | Uyumlu Android cihazda kalıcı eşlenmiş AHardwareBuffer. Little-endian göndericide TCP çıkış yuvasının sahipliğini devralabilir | İki özellik bağımsızdır. TCP, işletim sistemi ve ağ donanımı içinde kopyasız aktarım garantisi yok. RDMA uygulanmadı |

**Etkinleşme koşulları** — [Yükleyici](../../crates/inference/examples/stage/math.rs) her yerel katmanda birleşik `attn_qkv` veya ayrı `attn_q`, `attn_k`, `attn_v` arar. Ayrıca `attn_output`, `ffn_swiglu` ve `ffn_down` için birer paketli ağırlık yuvası ve yoğun RMS ağırlıkları arar. [Vulkan](../../backends/vulkan/src/lib.rs) 64 veya 128 elemanlı attention başlıkları, 1–2048 konumluk bağlam, KV bağlama sınırı ve çalışma alanını denetler. Dahili toplu işlem kapasitesi en az iki olmalıdır. Tek satırlık istek de uygun olabilir. Çok satırlı pencere bağımsız ve uyumlu diziler gerektirir. Aynı dizinin ardışık konumları bu şekilde paralelleşmez. `--trace-position` seçiliyse kalıcı zincir atlanır.

**Karışık QKV desteği** — `fused_groups` aynı türdeki matrisleri birleştirmeye devam eder. [Vulkan attention](../../backends/vulkan/src/attention.rs) farklı türlerde her matrisi kendi paketli biçiminde okur. Q ve K için Q4_K, V için Q6_K kullanılabilir. Üç ayrı projeksiyon aynı komut tamponuna kaydedilir. Her dizinin GPU çalışma alanındaki satır adımı Q, K ve V genişliklerinin toplamıdır. Katmanlar arasında CPU dönüşü veya yeniden kuantizasyon gerekmez. Her matris tek yuvaya sığmalıdır. İncelenen TinyLlama örneğinin 12 birleşik ve 10 ayrı QKV katmanı aynı zincire girebilir.

**Veri miktarı** — D = 2048 için bir FP32 satır 8 KiB. İki rank pipeline bir konum için gidiş ve dönüşte toplam 16 KiB taşır. 22 katmanlı iki rank tensor planında konum başına teorik yük aşağıdaki gibidir. İki yön dahildir. Başlıklar, token uzlaşması ve TCP ek yükü hariçtir.

| Plan | Toplama turu | FP32 | FP16 veya BF16 | INT8 ve ölçek |
| --- | ---: | ---: | ---: | ---: |
| Bölünmüş attention ve FFN | 44 | 704 KiB | 352 KiB | 176 KiB + 352 B |
| Yerel attention ve bölünmüş FFN | 22 | 352 KiB | 176 KiB | 88 KiB + 176 B |

Hesap her vektörün tek blokta belirtilen biçime sığdığını varsayar. Ek attention hesabı ve kodlama maliyeti nedeniyle bu oranlar hız kazancını göstermez.

**Senkronizasyon azaltma uygulandı** — İki rankta da tüm Q/K/V, attention çıktı ağırlıkları ve KV geçmişi yerel tutulur. [DAG](../../crates/inference/examples/stage/dag.rs) ve seri yol attention residual'ını yerelde ekler. FFN toplaması her katmanın veri bağımlılığını korur. `--tensor-sync auto` açık bir yüzde yoksa önce bu planı dener. Ağırlık ve KV bütçesi yetmezse bölünmüş plana döner. `ffn` yerel attention gerektirir, `full` iki turu korur. Farklı donanımlarda attention yuvarlama farkları birikebilir. [Test](../../tests/test_native_model.py) tek ve dört işte her rankın toplama sayısını ve örnek FP32 çıktısını denetler.

### Heterojen iki GPU için yerleşim

[Planlayıcı](../../theta_model/plan.py) açık bir paylaşım verilmediğinde kalibrasyon maliyetini ve iki bellek bütçesini kullanır. `ffn` ve yerel attention seçilen `auto` modlarında gate/up/down için tam kuantizasyon bloklarını dağıtır. Her iki rankın da ödediği attention maliyeti tahmine dahildir. Amaç daha geç tamamlanan rankın tahmini işini azaltmaktır. Elle verilen blok veya yüzde önceliklidir.

| Seçenek | İş dağılımı | Konum başına iletişim |
| --- | --- | --- |
| `--tensor-sync full` | Attention ve FFN dilimleri iki rankta hesaplanır | Katman başına iki karşılıklı toplama |
| `--tensor-sync head` | Tüm decoder ve KV rank 0'da. Yalnız sözlük projeksiyonu bölünür | Tahmin konumunda FP32 satır, aday önerisi ve doğrulanmış yanıt |
| `--tensor-sync ffn` | Her iki rank tüm attention katmanlarını ve kendi FFN dilimini çalıştırır | Katman başına bir karşılıklı toplama |
| `--tensor-sync layers` | Her rank ardışık bir katman grubunu kendi KV geçmişiyle çalıştırır | Grup sınırında bir gönderim ve seçim için bir dönüş |
| `--tensor-sync adaptive` | Tek dizi için toplam gecikme tahminini karşılaştırır | Seçilen plana bağlı |

Katman grupları veri bağımlılığı sırasını korur. Tek dizide iki bölüm sırayla çalışır. Normal pipeline dengelemesi bağımsız dizilerin iş hacmine göre seçilmeye devam eder. Adaptif planda iki maliyet yakınsa daha az ağ turu yapan katman grupları tercih edilir. FFN planı için en az %10 tahmini avantaj arayan bu pay bir sezgisel seçimdir. Projeksiyon örneği ve RTT tam katman maliyetini ölçmez. Karar yükleme anında verilir. `--profile` ile tekrarlanabilir maliyetler sağlanabilir.

**Hedef kural** — Hazır ve kaynakları uygun bağımsız bir iş varsa, başka bir isteğin ağ beklemesi o işin yürütülmesini durdurmamalı. Bir dizinin zorunlu matematiksel bağımlılıkları her durumda korunur. Tek istek için her an bağımsız iş bulunacağı varsayılmaz.

```mermaid
flowchart TB
    API["Yerel API ve CLI"] --> Q["İstek kuyruğu ve kabul"]
    subgraph CP["C2 / Control Plane"]
        Q --> S["Global planlayıcı ve bağımlılık grafiği"]
        P["Telemetri ve performans modeli"] --> S
        S --> K["KV sahipliği ve plan sürümü"]
        T["İsteğe bağlı merkezi token seçimi"] --> Q
    end
    S -->|Plan ve bütçe| A["Worker A · yerel kuyruk, GPU, KV"]
    S -->|Plan ve bütçe| B["Worker B · yerel kuyruk, GPU, KV"]
    A <-->|TCP · kısmi aktivasyonlar| B
    A -->|Yerel aday| T
    B -->|Yerel aday| T
    T -->|Seçilen kimlik| A
    T -->|Seçilen kimlik| B
```

- **Control Plane** grubu, ağırlık yerleşimini, bağımlılık şablonunu, sahiplikleri ve bellek bütçesini belirler. Planı önceden dağıtır. Her GPU çağrısı için PC'ye gidip gelmek gerekmez. Web arayüzü worker yönetimi ve gözlem içindir.
- **Worker** yerel hazır iş kuyruğunu, ağırlıkları, özel KV cache'i, GPU komutlarını ve aktarım tamponlarını yönetir. Hazır sonuçları doğrudan tüketiciye yollar. PC model katmanı çalıştırmadan aday karşılaştırması yapabilir.
- **Veri yolu** doğrudan worker iletişimini referans alır. Merkezi toplama tasarımı aynı iş yükünde alternatif olarak ölçülür. İlgili işlemin bütün girdileri gelince yalnızca o işlemin bağımlıları serbest bırakılır.
- **Teknoloji** Theta'nın kendi GGUF motoru, Rust çalışma zamanı, mevcut TCP/mTLS ve CPU, Vulkan, CUDA yolları korunur. Android NPU için operatör desteği ve kopya maliyeti ölçülen ayrı adaptör tasarlanır. Desteklenmeyen işlem için açık geri dönüş yolu gerekir.
- **Alternatifler** C++20/Asio, TCP ve FlatBuffers önerilerini ayrı teknik kararlar olarak tut. Bir değişikliği ancak eşdeğer güvenlik, doğruluk ve aynı yükte ölçülen faydayla kabul et. Kilitli protokol sürümünü ve eski worker ile uyumsuzluk testini kaydet.

### Görev ve bağımlılık sözleşmesi

| Nesne | Zorunlu bilgi | Korunacak özellik |
| --- | --- | --- |
| Görev | Plan sürümü, epoch, istek, dizi, konum, katman, işlem, shard, blok, deneme | Eski veya yinelenen sonuç farklı işi tamamlayamaz |
| Bağımlılık | Beklenen katkı kimlikleri, gelenler bitmap'i, kalan sayı, toplama türü | Aynı katkı yalnız bir kez sayılır. Sıfıra geçiş bir kez kuyruğa alır |
| Tampon | Şekil, veri türü, bayt aralığı, sahip, nesil, GPU ve ağ tamamlanma bilgisi | Son tüketici bitmeden bellek yeniden kullanılamaz |
| Worker | Backend, bellek bütçesi, operatör süreleri, kuyruk yaşı, RTT, bant genişliği, ısı | Güncelliğini yitiren profil yerine güvenli varsayılan kullanılır |
| Zamanlama | Öncelik, tahmini iş süresi, yerel son tarih, iptal durumu | Farklı cihazların monoton saatleri doğrudan karşılaştırılmaz |

```text
bekliyor → hazır → çalışıyor → sonuç hazır → tüketiciler tamamlandı → serbest
                        ↘ iptal veya hata → uçuşta kalan işleri boşalt → serbest
```

Gönderme ve alma için tek bir mesaj yönlendiricisi kullan. Aynı anda gelen sonuçları kimlikleriyle eşleştir. Bir katkı eksikse süre aşımında işi başarısız say. Eski planın KV durumu yeni planda sessizce kullanılmamalı.

## 3. A — Ölçüm ve kritik yol

### A2–A4, G1 ve H1 uygulama kaydı

- **A2** — [Koşu matrisi](../../benchmarks/inference/ahtp.py) her turda ilk yapılandırmayı değiştirir. Her oturumda ısınmadan sonra izsiz isteği ve varsa en yavaş decode konumunun izli tekrarını kaydeder. Tekrarda aynı gecikmenin oluşması garanti edilmez. Her telefonun bütçesi ayrı uygulanır. Bütçeye sığmayan, tokenları veya TinyLlama FP32 sayaçları uyuşmayan koşular kıyas dışıdır.
- **A3** — [TCP aracı](../../crates/inference/examples/ahtp_net.rs) 22 × 4 KiB ve 44 × 8 KiB zincirlerinde ikinci rankı her turda 0/1/3/5 ms geciktirir. [Analiz](../../benchmarks/inference/ahtp_net.py) aynı oturum, rank, yük, tur ve örneğin gecikmesiz kaydına göre farkı verir. Uç adresi değişirse seri iptal edilir. MTU ve paket kaybı gözlemi desteklenmediğinde alanlar boş kalır. Fiziksel arayüz doğrulaması ayrıca gerekir.
- **A4 ve G1** — [Kritik yol](../../benchmarks/inference/ahtp_path.py) epoch, konum, adım, katman ve boyutu denetler. Göndericide GPU sonucu hostta hazır olduğunda, TCP yazımı kabul ettiğinde ve yerel FIN verildiğinde kaydedilen zamanlar alıcının saatinden çıkarılmaz. Token ACK ayrı tutulur. Vulkan'ın eşzamanlı iz yolunda açık tampon kopyaları, host okuma ve yazmaları, submit ve bekleme operatör bazında raporlanır. Readback için yapılan kopya iki sayaçta da görünür. Sayaçları toplama. Asenkron yolun ayrı profili aşağıda açıklanıyor. İki telefonun fiziksel performans kabulü açık.
- **H1** — Doğrudan FP32 SUM aynı süreçte ve yerel TCP/mTLS üzerinde ortak testten geçti. Grup ve epoch oturuma, sıra ve şekil çağrıya bağlıdır. İptalde özel toplam atılır. Başarısız oturumu yeni bir istek için kullanma. GPU üzerinde yerleşik toplama kendi tampon yolunu korur.

### Referans deney

TinyLlama 1.1B Chat Q4_K_M, aynı dosya özeti, `Once upon a time`, greedy, bağlam 128, pencere 1, en çok 100 çıktı. PC yalnızca koordinatör. Ağırlık yükleme, prefill, decode, API kuyruğu ve kapanış ayrı zamanlanır. Tek cihazda bütçe yetmiyorsa güvenli bütçeyi yeniden belirle ve farkı kaydet. Sığmayan koşulu hız kıyasına katma.

1. Birinci telefon tek başına, ikinci telefon tek başına, pipeline, TP 50/50 ve TP 75/25 koşularını sırayı değiştirerek çalıştır. Önce ısınma, sonra yapılandırma başına en az beş tekrar önerilir. Önceki tekil koşuları yalnızca başlangıç referansı say.
2. Cihaz başına monoton saat kullan. CPU kuyruğa giriş, hazır olma, submit, GPU başlangıç/bitiş, readback, gönderme, ilk/son bayt, toplama, seçme, ACK ve teslimi ilişkilendir. İzleri sabit kapasiteli tamponda tut. Düşen olayları ve izleme açık/kapalı farkını yaz.
3. TCP üzerinde 104 B kontrol çerçevesi ile 1/4/8/16/32 KiB veri yüklerini dene. Sıcak bağlantıda çift yönlü aktarım, ping-pong ve 44 ardışık değişimi ölç. Bir eşe 1/3/5 ms yapay gecikme ekleyerek bekleme ayrımını doğrula.
4. Son tamamlanan bağımlılıktan geriye yürü. Bir GPU çağrısını hem host süresi hem GPU süresi olarak iki kez toplama. `forward_ns` içinde `gpu_dispatch_ns` bulunabilir. `transfer_wait_ns` eşin geç hazır olmasını da içerir. `token_sync_ns` ayrı raporlanır.

**Sayaç kontrolü** — Beş giriş ve EOS olmadan 100 çıktı için 104 konum işlenir. 22 katman × 2 toplama × 104 konum = **4.576 mantıksal All-Reduce**. Rank sayaçlarını toplama. 2.048 FP32 eleman, mesaj başına 8 KiB eder. İki rank için her birinin beklenen gönderimi 35,75 MiB, alımı da 35,75 MiB. Protokol ek yükü ve yeniden iletim ayrıdır.

**Merkezi alternatif** — Tüm kısmi vektörler PC'ye gidip toplam her worker'a dönerse konum başına yük yaklaşık `2 × N × 44 × 8 KiB` olur. İki worker için 1,375 MiB, on worker için 6,875 MiB. Bunlar teorik uygulama verisidir. Paylaşılan Wi-Fi üzerindeki gerçek maliyeti ve sunucunun kuyruk gecikmesini ayrıca ölç.

## 4. B — Donanıma göre yerleşim

**B1.** GQA grubunu koru. Dört KV başlığında 3/1 paylaşımı 24/8 sorgu başlığına karşılık gelir. FFN'de 5.632 kanalı 256 elemanlık 22 blok olarak ele al. Mevcut %75 planı 11 katmanda 16, diğer 11'inde 17 blok kullanır. Attention sabitken 17/5, 18/4, 19/3 ve 20/2 adaylarını bellek kontrolünden geçir. Gate ve up satırları ile down sütunları aynı aralığı kapsamalı. Farklı shard'lar arasında boşluk veya çift sahiplik olmamalı.

**B2.** Eşit büyüklükte iş için kapasiteyi yaklaşık ters servis süresinden, farklı dilimlerde iş miktarı / süre oranından başlat. Bu tahmini gerçek operatör ölçümüyle düzelt. Her backend için Q/K/V, attention, çıkış projeksiyonu, gate/up, down, logits ve kopyaları ayrı ölç. Prefill ve decode tablolarını ayır. Sabit dispatch maliyeti, ısı ve ağ etkileri yüzünden süreyi dilim genişliğiyle doğrusal kabul etme.

**B2 uygulaması.** [Kalibrasyon tablosu](../../theta_model/calibration.py) doğrulanmış istekleri cihaz, backend, sürücü, stage ikili dosyasının özeti, ağırlık biçimleri ve şekilleri, faz, bağlam aralığı, gerçek satır sayısı, katman, KV başlığı ve FFN genişliğiyle saklar. Bağlam aralığının üst sınırı, işlenen konum sayısını kapsayan en küçük ikinin kuvvetidir. Birleşik QKV ve gate/up tek işlemdir. Karışık fazlar ayrı saklanır. Eksik bir rank bütün isteğin kaydını geri alır. Termal sınırı bildiren istekler kalibrasyona alınmaz.

[Planlayıcı](../../theta_model/plan.py) pipeline kesimi ve yerel attention ile FFN paylaşımı için eşleşen son 31 örneğin medyanını kullanır. `cost_sources` alanı doğrudan tensor katmanı, kalıcı decoder kernel toplamı veya attention ve FFN servis sürelerinin toplamını ayırır. Kalıcı decoder için başlık, kopyalar ve tüm pencereye ait bekleme her katmana yeniden yazılmaz. `projection_macs_per_ns` projeksiyon iş miktarının seçilen süreye oranıdır. Sürücü veya ikili dosya değişince `stale_costs` eski kayıtları bildirir. Eşleşmeyen genişlikte başlangıç tahmini korunur. [Doğruluk testleri](../../tests/test_calibration.py) katman kesimi, FFN dağılımı ve hatalı örneklerin dışlanmasını kapsar.

**B3.** Adayları önce bellek ve kuantizasyon hizalamasıyla ele. Bütçeye ağırlıkları, kopyalanan embedding ve normları, KV alanını, geçici aktivasyonları, ağ tamponlarını ve sürücü payını ekle. FP32 KV baytı yaklaşık `2 × 4 × yerel KV başlığı × başlık boyutu × yerel katman × ayrılmış konum` olur.

```text
katman süresi ≈ en geç biten attention + örtüşmeyen ilk aktarım
              + en geç biten FFN + örtüşmeyen ikinci aktarım
token süresi ≈ embedding + katman süreleri toplamı + çıktı başlığı + seçim ve onay
```

İletişim ölçümüne eş beklemesini ikinci kez ekleme. En iyi birkaç adayı cihazda dene. Seçilen adayın gerçek süresini en iyi ölçülen süreden çıkararak seçim kaybını kaydet.

**B4.** Hızlı uyarlamada mevcut ağırlıkların izin verdiği hazır işleri ve yeni istekleri yönlendir. Yavaş uyarlamada yeni planı hazırla, ağırlıkları doğrula ve tüm katılımcılardan kabul al. İlk sürümde istek sınırında geç. Aktif taşıma deneyi için KV sahipliği, geri dönüş ve sürüm uyuşmazlığı testleri zorunlu. Beklenen kalan süre kazancı taşıma maliyetini karşılamıyorsa yerleşimi koru.

### B3 ve B4 uygulama kaydı

[Optimizer](../../theta_model/optimizer.py) tek dizi hizmet süresi için 1–4 worker içinden uygun alt kümeleri tarar. Ardışık katman kesimleri dinamik programlamayla bulunur. İki rankta tam TP ve yerel attention seçeneklerinde GQA grubu, down ve attention çıktı blokları, katman bazında FFN genişliği, çoğaltılan ağırlıklar, KV ve geçici bellek hesaba katılır. FFN araması her rank için sabit kesimle bulunan güvenli bellek sınırında kalır. Farklı katmanlarda ters yönde bellek dengelemesi gerektiren tüm kombinasyonları taramaz.

[Oturum](../../theta_model/placement.py) planı istek sınırında yeniden değerlendirir. Yeni manifest nesli ve rank ağırlık özetleri doğrulanır. Hazırlık başarısızsa uygun eski grup korunur. Kullanılamayan veya bütçeyi aşan eski grupla devam edilmez. Aktif KV taşınmaz. [Router](../../theta_model/groups.py) yüklü gruplarda kuyruk, tahmini süre ve termal sınıra göre yönlendirir. Tek oturumlu aynı APK üstünde çift yüklemeye izin verilmez.

[Doğruluk testleri](../../tests/test_placement.py) yavaş ve düşük bellekli rank eleme, katman başına kesim, yeni rota, çift tahsis, geçiş maliyeti, hatalı manifest ve farklı nesillerde çıktı eşleşmesini kapsar. Tahmin hatası ve kayıp gerçek isteklerin karşılaştırılabilir kayıtlarından üretilir. Otomatik deneme çalıştırılmaz. Fiziksel cihazda performans kabulü açıktır.

### B2–B4 ve K1 için yerleşim kararı

[Bugünkü FFN hesabı](../../theta_model/plan.py) yerel attention maliyetini her iki ranka da yazar. TinyLlama örneğinde 2.048 genişlik, 32 sorgu başlığı, 4 KV başlığı ve 5.632 FFN kanalı vardır. Projeksiyon sayısını ortak boyuta bölerek elde edilen yaklaşık iş yükü şöyledir.

| Bileşen | Hesap | Göreli yük |
| --- | --- | ---: |
| Yerel attention projeksiyonları | `2 × 2048 × (32 + 4) / 32` | 5.120 |
| Tam FFN | `3 × 5632` | 16.896 |
| Tek FFN bloğu ve yerel attention | `5120 + 3 × 256` | 5.888 |

Zayıf cihaza FFN kanallarının yalnızca 1/22’sini vermek bile tam katman projeksiyon yükünün yaklaşık %26,74’ünü bırakır. Bu oran süre tahmini değildir. Bağlama bağlı attention, bellek bant genişliği ve ağ beklemesi ayrıca hesaba katılır.

1. B2 maliyet kayıtlarını cihaz, backend, ağırlık biçimi, katman şekli, bağlam aralığı ve satır sayısıyla anahtarla. Sürücü ya da kernel değiştiğinde eski tahmini işaretle.
2. B3 her katmanda tam TP, yerel attention ile bölünmüş FFN ve iki rankta tam çoğaltma adaylarını kıyaslasın. Attention kesimi tam GQA gruplarına, FFN kesimi kuantizasyon bloklarına uysun. Planı yüklemede sabitle. Katman başına KV yerleşimini ve beklenen toplama sayısını manifestte belirt.
3. B4 ve H8 tek cihazı da aday tutar. Bellek ve erişim sınırlarını geçemeyen adayları eler. Kalanları tek dizi gecikmesi veya toplam iş hacmi hedefine göre sıralar. İkinci cihaz yalnız kapasite için gerekiyorsa bunu seçim gerekçesine yaz. Kullanıcının açıkça istediği TP modunu sessizce değiştirme.

### B5–B6 için model desteği

[GGUF okuyucusu](../../theta_model/gguf.py) ile planlayıcı arasında mimariye özel bir sözleşme tanımla. Her strateji tensör adlarını, bölünebilir eksenleri, replika ağırlıkları, KV sahipliğini ve gerekli collective işlemlerini bildirsin. Önce mevcut Llama planını aynı çıktıyla üret. Yeni mimarileri ayrı doğrulama örnekleriyle ekle. MoE deneyinde uzman seçimi, yönlendirme ağırlıkları ve token sırasını tek cihaz sonucuyla karşılaştır. Uzmanlar arası trafik kazancı siliyorsa dağıtımı kapalı tut.

## 5. C — Hazır işlerin asenkron yürütülmesi

**Uygulanan bölüm (C1–C4, G7, J13)** — [Stage zamanlayıcısı](../../crates/inference/examples/stage/dag.rs) model yüklenirken birden dört işe kadar bağımlılık grafiği şablonlarını oluşturur. Girdi, RMSNorm, projeksiyon, residual veya ranklar arası toplama ve çıkış ayrı düğümlerdir. Attention ve FFN içindeki birleştirilmiş işlemler kendi projeksiyon düğümlerinde kalır. Aynı dizinin aynı katmandaki KV yazmaları ve ağ mesajları için sıra korunur. Diğer düğümler son bağımlılıkları tamamlanınca hazır kuyruğuna girer.

**Kalıcı DAG** — Uyumlu pencerelerde aynı hazır iş kuyruğu `ResidentInput → Decoder → Send` grafiğini yürütür. Giriş düğümü tek eşleme ile satırları doldurur. Yerel embedding CPU kuyruğunda, pipeline alımı asenkron ağ yolunda çalışır. `Decoder` tüm yerel katmanları GPU gönderim kuyruğuna tek iş olarak verir. Tamamlanma olayı gelmeden KV imleçleri ilerlemez ve gönderim başlamaz. İki rankta veya doğrudan pipeline bağlantısında rank 0 için `Return` düğümleri de grafiktedir. Her dönüş kendi gönderimini ve önceki dönüşü bekler. Sonraki satırın gönderimi önceki dönüşü beklemez. Üç veya daha fazla ranklı merkez aktarmasında eski sıralı iletim korunur.

**C4 yürütmesi uygulandı** — [Denetleyici](../../theta_model/runtime.py) tüm rankların kalıcı zincir kapasitesine göre tur başına bir ila dört pencere seçer. [DAG](../../crates/inference/examples/stage/dag.rs) her pencere için ayrı bir giriş ve decoder düğümü oluşturur. Her giriş yalnızca önceki girişin bitmesini bekler. GPU, ilgili giriş ve önceki decoder tamamlandığında ilerler. Gönderim, kendi GPU sonucunu ve önceki gönderimi bekler. Dönüşlerin sırası bağımsız korunur.

```text
Giriş     RX0 ────→ RX1 ────→ RX2
GPU          └─→ GPU0 ───→ GPU1 ───→ GPU2
Çıkış                └─→ TX0 ────→ TX1 ────→ TX2
```

Örneğin TX0 beklerken GPU1 ve RX2 hazır olabilir. GPU çalışma alanı aynı anda yalnızca bir decoder tarafından kullanılır. Giriş, yuvayı CPU kuyruğunda ayırır. Havuz doluysa bildirim beklenirken GPU ve gönderim olayları işlenebilir. Her dizi bir turda en fazla bir kalıcı pencereye girer. Token seçimi ve ACK sırası tur sonunda korunur. [Kullanım ve sayaçlar](../quick-start.md#bağımsız-vulkan-pipeline-pencereleri) ile [entegrasyon testi](../../tests/test_native_model.py) tek pencereye dönüşü de kapsar.

İki CPU iş parçacığı aynı salt okunur ağırlıkları paylaşır. GPU gönderimi ve Vulkan tamamlanma beklemesi farklı iş parçacıklarında yürür. Kuyruk başına dört iş sınırı vardır. Her konumun aynı anda en fazla bir etkin düğümü bulunur. İptalde bekleyen sonuç kanalı kapanır. Çalışmaya başlamış GPU işinin KV referansı ve okuma tamponu tamamlanmaya kadar korunur. DAG yolundaki host tamponları ile kalıcı zincirin paylaşım yuvaları ayrı izlenir. D = 2048 için dört yuvanın azami FP32 yükü 4 × 4 × 2048 × 4 = 128 KiB. Bu hesaba GPU çalışma alanı, KV ve 1 MiB Vulkan okuma havuzu dahil değildir.

Dört bağımsız işin 24 tamamlanma sırası, yinelenen bildirim, ortak KV sırası, dört Vulkan sonucunun ters sırada tüketilmesi, iptal, canlı kabul ve sürüm uyumluluğu sınandı. Yerel Vulkan ve iki ranklı CPU tensor testleri dört işlik pencerenin çıktısını sıralı yürütmeyle karşılaştırır. C4 kapsamında örtüşme süresi ve hız kazancı ölçülmedi.

**C1.** Bağımlılık grafiğini model yüklenirken şablon olarak oluştur. Her dizi ve konum için yalnızca değişen durumu ayır. Yerel bağımlılıkları worker çözsün. Global scheduler plan sürümünü ve grup sınırlarını yönetsin.

```text
RMSNorm → Q, K, V → RoPE ve KV → yerel attention → çıkış katkısı
       → toplama → residual → RMSNorm → gate ve up → SwiGLU → down
       → toplama → residual → sonraki katman
```

Q/K/V aynı girdiden, gate ve up aynı normalize vektörden hesaplanabilir. Bağımsız olmak ayrı kernel gerektirmez. Birleştirilmiş çağrıyla kıyasla. Attention toplamı tamamlanmadan aynı konumun FFN girdisini kesinleştirme. Sonraki kesin decode konumu önceki seçime bağlıdır.

**C2–C4.** Hazır işler, GPU submit, CPU hesaplama, ağ gönderme/alma ve tamamlanma için sınırlı kuyruklar kur. Bloklayan sürücü çağrısını ağ yürütücüsünden ayır. A isteği veri beklerken B'nin hazır GPU işi başlayabilsin. Bağımsız iş yoksa beklemeyi “hazır iş yok” olarak işaretle. Kuyruk doluysa kabulü yavaşlat. Çift tamponda yazan GPU, okuyan ağ görevi ve son tüketici bitmeden nesli değiştirme. Sıralı süre ile örtüşen süre farkını aynı iş ve bellek bütçesinde ölç.

**C5 uygulaması** — `--reduce-block` ile numaralı bloklar tek TCP akışında alınır. Doğrulanan her blok özel projeksiyon vektörüne eklenir. Son boyut ve FIN doğrulaması başarılı olduğunda residual bir kez uygulanır. Eksik, yinelenen, sıra dışı ve kısa son bloklar için doğruluk testleri bulunur. Zaman karşılaştırması yapılmadı.

**C5.** Farklı çıktı aralıklarını doğru ofsete yerleştir. Aynı çıktı elemanına ait katkıları topla. Yerel tüketilebilen sütunları sırf birleştirmek için taşıma. Parçalı toplamada residual'ı yalnız bir kez ekle. 8 KiB aktivasyonu 512 B, 1, 2, 4 ve 8 KiB parçalarla dene. Erken gelen blokları işle, tüm vektöre bağımlı RMSNorm için tamamlanma koşulunu koru. FP32 toplama sırasının etkisini sabit sıra referansıyla ölç. Eksik, çift ve sıra dışı blokları sınamadan etkinleştirme.

### Düşük seviyeli GPU deneyleri

Bu deneyler A1, B2, C3, C4 ve E4 ile G ve I gruplarında ortak kullanılır. [Vulkan packed kernel](../../backends/vulkan/src/packed.wgsl) ve [CUDA kernel](../../backends/cuda/src/project.cu) üzerinde aynı şekilleri kullan. Android Vulkan sonuçlarını masaüstü CUDA sonuçlarından ayrı tut.

| Deney | Tek değişken | Ölçüm ve başarısızlık kontrolü |
| --- | --- | --- |
| Kuantize GPU kernel | Q4_K, Q6_K ve Q8_0 için paket çözme, ölçek yükleme ve dot product varyantları | Gerçek dilimlerde süre/satır, sayısal hata ve kalan son blok. Tam FP32 ağırlık kopyası oluşuyor mu? |
| GPU bellek erişimi | Hizalama, ardışık yükleme, workgroup boyutu, yerel bellek kullanımı | Etkin GB/s, erişilebiliyorsa cache isabeti, register taşması ve doluluk. Tahmini baytları DRAM sayacıyla karıştırma |
| Kernel fusion | QKV, gate/up + SwiGLU, residual + norm ve argmax'ı ayrı ayrı karşılaştır | Dispatch sayısı, ara yazım baytı, GPU süresi, en büyük logit farkı. Artan register baskısı kazancı siliyor mu? |
| CPU–GPU veri hareketi | Kalıcı ağırlık, eşlenmiş tampon, staging ve yalnız gerekli çıktı okuması | Token başına kopya sayısı ve bayt, map/flush/invalidate, readback beklemesi. Paylaşımlı bellekte de doğrula |
| Operatör dispatch maliyeti | Komut tamponu ve descriptor yeniden kullanımı, toplu submit, fence sıklığı | CPU kayıt süresi, submit→başlangıç, GPU timestamp aralığı, boşluklar. Host çağrı süresini kernel süresi sayma |
| CPU sıcak döngüsü | Vektör ve paket tamponu havuzu, kilit kapsamı, olay toplama | Allocation, memcpy, sistem çağrısı ve bağlam geçişi/token. Android'de izin olduğunda Perfetto veya simpleperf kullan |

Her varyantı önce aynı girdiyle Theta CPU referansına karşı dene. Hata toleransını deneye başlamadan kaydet. Ardından iki cihazlı uçtan uca koşuyu tekrarla. Yerel hızlanma kritik yolu değiştirmiyorsa otomatik olarak varsayılan yapma.

## 6. D — Son cihaz, çıktı projeksiyonu ve token koordinasyonu

Pipeline'da son worker gizli aktivasyonu rank 0'a döndürür. Tensor modunda ara toplamlar zaten iki cihazda oluşur. Tek konum için tek token seçilir. Seçim, token onayı ve PC'de metne dönüştürme farklı maliyetlerdir.

| Deney | Akış | Karşılaştırma |
| --- | --- | --- |
| Mevcut yol | Rank 0 logits ve argmax, ardından eşlerin ACK'leri | Seçim, dağıtım ve en geç ACK süreleri |
| Son aşamada seçim | Pipeline son cihazında norm ve çıktı başlığı, geri dönen token kimliği | Aktivasyon aktarım tasarrufu, bağlı embedding kopyası ve ek GPU yükü |
| Son toplamı tek alıcıya gönderme | TP son FFN katkıları yalnız çıktı başlığı sahibinde toplanır | Diğer rank'ın son vektöre ihtiyacı yoksa bir yönün kaldırılmasını doğrula |
| D1–D2 | Vocabulary satırları dağıtılır. Yerel skor ve global kimlik PC'ye gider. PC kazananı yayınlar | Aynı adaylarla PC ve rank 0 seçimini karşılaştır. Merkezi yola eklenen turu ölç |

**D1–D3 uygulaması** — İki ranklı tensor planında `--vocab-shards rank0` ve `--vocab-shards pc` yerel greedy adaylarını birleştirir. Vulkan tek paketli dilimde kimlik ve skoru sekiz baytta okur. PC yanıtı bağımsız olarak doğrulanır. [Seçim kodu](../../crates/inference/examples/stage/selection.rs) ve token onayı plan, epoch, adım, dizi ve KV konumuna bağlıdır. Onay beklerken sıradaki bağımsız dizinin çıktı projeksiyonu çalışabilir. Onay süresi 30 saniyedir. Hatalı veya gecikmiş onay grubu durdurur. Adaptif USB oturumunda kopma sonrası kesinleşmiş tokenlardan KV yeniden kurulur. Bağımsız satırlar pencere onayını paylaşır.

**D1.** Greedy için her dilim en yüksek skor ve global kimliği yollar. Eşitlikte küçük global kimliği seç. FP32 skor ve u32 kimlik, üst veri hariç rank başına 8 bayt eder. Yerel Top-K listelerinden global Top-K üretilebilir. Tam Top-P için eksik olasılık kütlesini yok sayma. İlk aşamada doğrulanmış tam logits yoluna dön.

**İki cihazda çıktı projeksiyonu.** `--tensor-sync head` seçildiğinde KV ve decoder ilk cihazda kalır. Son FP32 aktivasyonu ikinci cihaza gider. İlk cihaz kendi adayını gönderir. İkinci cihaz adayını, aldığı öneriyi ve hesapladığı kazananı tek bir onayda döndürür. İlk cihaz aynı kazananı bağımsız olarak doğrulamadan token yayınlamaz. Eşit skorda küçük kimlik kazanır. Bu yol tek akış gecikmesine yöneliktir ve katman paylaşımından ayrı ölçülmelidir.

**Bağımsız diziler.** Uyumlu iki aşamalı Vulkan planında iki veya dört satırlı Q4_K ve Q6_K projeksiyonları her çift için ağırlıkları bir kez açar. Pencere onayı iki uçta destek varsa dizi ve konum sırasını tek yanıtta doğrular. İzleme ve spekülatif üretimde ayrı onay korunur. Tek satırlı Q4_K yolu dört komşu sütunu birlikte işler. Toplama sırası değişebildiği için doğruluk kontrolü hem sayısal toleransı hem greedy çıktıyı kapsamalıdır.

**D2–D3.** Seçimi plan sürümü, epoch, istek, dizi ve KV konumuyla ilişkilendir. ACK beklerken başka dizi ilerleyebilsin. Sonraki çerçeveye ACK eklenmesi denenecekse dairesel beklemeyi önlemek için süreli bağımsız ACK ve EOS kapanış yolu ekle. Onaylanmamış sonucu kesin çıktı olarak yayınlama. Kayıp, yinelenen ve geç ACK, kopma ve geri bağlanma testlerinde aynı konum en fazla bir kez teslim edilmeli.

## 7. E — Continuous batching ve çoklu istek yürütme

[API scheduler](../../theta_model/server.py) güncel worker grubunda EOS veya limit ile biten diziyi doğrulanmış token özetinden sonra teslim eder. Her dizi KV rezervasyonunu bir kez iade eder. Grubun son raporunda her rankın özetleri denetlenir. Kuyruk başındaki sığmayan istek en fazla üç kez geçilebilir. Aktif bir HTTP isteğini ayrı iptal etme yolu açık kaldı.

**E2 uygulaması** — [CPU sayfaları](../../crates/inference/examples/stage/pages.rs) ve [Vulkan sayfaları](../../backends/vulkan/src/pages.rs) her katmanda bir tokenın K ve V satırlarını birlikte tutar. Sayfa boyutu bayt olarak `8 × yerel KV başlığı × başlık genişliği` değeridir. Tek tokenlık sayfada kullanılmayan kuyruk elemanı yoktur. Sayfa tablosu ve boş alan maliyeti ayrıca hesaba katılır. GPU katman havuzu tam bağlam için yer ayırır ve mantıksal konumları gerektikçe fiziksel satırlara bağlar. Son okuyucu tamamlanıncaya kadar tabloya ait sayfalar iade edilmez. Reddedilen taslağın satırı bir sonraki yazmada yeniden kullanılır.

**E3 uygulaması** — `--prefill-chunk` dizi başına giriş konumunu sınırlar. Pencereden büyük gruplar dönüşümlü çalışır. Hazır decode varsa en az bir yuva ayrılır. Konumlar aynı KV bağımlılıklarını izler. Uygun projeksiyonlar E4 üzerinden birleştirilir.

**E4 uygulaması** — Kalıcı zincir seçilmediğinde [DAG](../../crates/inference/examples/stage/dag.rs) iki ila dört uyumlu satırı aynı katmanda toplar. Vulkan çalışma gruplarının ikinci boyutu dizi satırını seçer. Birleşik veya ayrı paketli Q/K/V, RoPE, attention ve çıktı projeksiyonu tek gönderimde çalışır. Her satırın konumu ile KV tablosu ayrıdır. Aynı dizinin ardışık konumları attention için sıralı kalır. Paketli SwiGLU ve down projeksiyonları ayrı bir toplu gönderimde çalışabilir. Desteklenmeyen katmanlar tekil yolu kullanır. Doğruluk testleri farklı konum ve sıradaki satırları tekil sonuçlarla karşılaştırır. GEMM ve hız karşılaştırmaları açık kaldı.

- **E1** — Dizi başına doğrulanmış tamamlanma olayı yayınla. EOS, limit, iptal ve hata durumunda rezervasyonu tam bir kez iade et. Dolu kuyrukta sığan isteği seçerken eski isteğe bekleme sınırı koy. Yavaş istemci diğerlerini durdurmasın.
- **E2** — Mantıksal KV konumlarını sahip ve nesil taşıyan sabit boyutlu sayfalara eşle. Son GPU okuyucusu bitmeden sayfayı iade etme. Kısmi son sayfa israfı, tepe bellek ve tahsis maliyetini ölç.
- **E3** — Prefill'i parçalara ayırıp her turda decode için bütçe bırak. Causal mask, pozisyon ve KV yazma sırasını kontrol et. Parça boyutu ve eşzamanlı istek sayısını ayrı ayrı değiştir.
- **E4** — Aynı katmandaki uyumlu dizileri tek GPU çağrısında işle. Sıralı GEMV, batched GEMV ve GEMM'i aynı etkin token sayısında karşılaştır. Her dizinin maskesi, KV tablosu ve çıktı sırası kendisine ait olmalı.

**Zorunlu test** — Uzun A sürerken kısa B katılır ve A bitmeden yanıt alır. C, B'nin bıraktığı alanı kullanır. B'nin tekil ve toplu çıktıları karşılaştırılır. Aynı testi B iptal edildiğinde, erken EOS aldığında ve istemci bağlantısı kapandığında tekrarla. 1/2/4/8 istemcide ortak bağlam bütçesini aşmadan kuyruk süresi, adalet, tepe bellek ve toplam token/s kaydet.

### E6 → E5 · Ortak istemlerde KV sayfalarını yeniden kullanma

Önce [GPU sayfa tablosuna](../../backends/vulkan/src/pages.rs) referans sayımı ve yazarken kopyalama ekle. Tamamlanmış ortak sayfaları salt okunur tut. Yeni token için özel sayfa ayır. Kısmen dolu paylaşılan bir sayfaya yazmak gerekirse yalnız o sayfayı ayırıp kopyala. İptal edilen bir isteğin sayfasını diğer okurlar ve GPU işleri bitmeden geri verme.

E5 en uzun ortak **token kimliği** dizisini arar. Anahtar yetki alanı, model ve tokenizer özeti, RoPE ayarları, KV biçimi ve yerleşim sürümünü içerir. Tam eşleşmede logits saklanmıyorsa son tokenı yeniden işle. Ranklar istek kabulünde doğrulanmış ortak uzunluğu kararlaştırır. Bir rankta kayıt eksikse güvenli ortak sınıra veya sıfıra dön. Decode döngüsüne yeni bir onay turu ekleme.

Bellek baskısında kullanılmayan en eski kayıtları önce çıkar. Soğuk referansta önbelleği kapat. Sıcak koşuda eşleşen token, yeniden hesaplanan token, kopyalanan sayfa, TTFT ve tepe KV belleğini kaydet. Farklı son ekler, tam eşleşme, eşzamanlı iptal ve plan değişiminde önbelleksiz çıktıyla karşılaştır.

## 8. F — Isı, ölçek ve speculative decoding

**F1 uygulaması** — Termal izleme varsayılan olarak kapalıdır. Etkinleştirildiğinde [rank izleyicisi](../../crates/inference/examples/stage/thermal.rs) sensör okumalarını ayrı bir iş parçacığında yapar. Okumalar arasında en az iki saniye vardır. Android uygulaması beş saniyelik servis döngüsünde güncellenir. Aynı zaman damgalı örnek ikinci kez sayılmaz. Eksik gözlem ısının düştüğü anlamına gelmez.

Her rank aynı etkin satır sayısı, konum aralığı ve üretim evresi için son beş yerel hesap maliyetinin medyanını ilk beş örneğin medyanıyla karşılaştırır. Üç ardışık taze okumada Android sistem durumu en az 3 ise veya ısınmaya en az %25 maliyet artışı eşlik ediyorsa baskı bildirir. Isınma sinyalleri sistem durumunun en az 2, GPU sıcaklığının en az 85 °C veya batarya sıcaklığının en az 42 °C olmasıdır. Üç toparlanma örneğinde erişilebilen değerlerin üst sınırları sırasıyla 1, 75 °C ve 38 °C'dir. Baskıyı tetikleyen sensör tekrar okunabilmelidir. Karşılaştırılabilir maliyet varsa artış en fazla %10 olmalıdır. Bu eşikler zamanlayıcının başlangıç ayarlarıdır.

[Grup denetleyicisi](../../theta_model/runtime.py) tüm rank raporlarını doğruladıktan sonra yalnızca bir sonraki isteğin eşzamanlılığını değiştirir. Mevcut ağırlık yerleşimi ve KV sahipliği sabittir. Uzun yükte geçiş kazancı, otomatik ağırlık taşıma ve kalıcı hız karşılaştırması açık kalır. [Kullanım ve rapor alanları](../quick-start.md#termal-adaptasyon).

**F2 uygulaması** — [Grup yönlendiricisi](../../theta_model/groups.py) iki ila dört bağımsız model kopyasını yönetir. Her grubun plan kimliği, epoch sayacı, bellek kotası, KV sayfaları ve istek kuyruğu ayrıdır. Bir grubun süreç kaybı veya iptali diğer grupları sıfırlamaz. [Kullanım](../quick-start.md#bağımsız-hesaplama-grupları). Tek büyük grupla performans karşılaştırması ertelendi.

| Aşama | Deney tasarımı | Karar |
| --- | --- | --- |
| F1 | Soğuk ve sürekli yükte ilk/son çeyreği karşılaştır. Frekans, sıcaklık ve şarj durumunu kaydet. Sensör eksikliğini belirt | Kayan pencerede kalıcı düşüş ve iki ayrı geçiş eşiği kullan. Tek sıçramada plan değiştirme |
| F2 | Aynı kaynak havuzunda tek büyük grup ile bağımsız küçük grupları karşılaştır. Gruplardan birini kopar | Her grubun epoch, kota ve iptal kapsamı ayrı kalmalı |
| F3 | Tek worker, TP, pipeline, hibrit, merkezi toplama ve doğrudan bağlantıları kıyasla. Çoklu rank desteği hazır olunca halka ve ağaç ekle | Etkileşimli istekte gecikme, toplu yükte kapasite, büyük modelde belleğe sığma hedefini kullan |
| F4 | Mevcut tekrar eden istem son eki önerisini referans al. Taslaksız, istemden taslak ve küçük yardımcı model seçeneklerini farklı taslak uzunluklarıyla dene | Ek ağırlık, KV, ağ ve doğrulama dahil kabul edilmiş token/s artıyorsa kullan |

**On cihaz senaryosu** — On bağlı cihazı otomatik olarak aynı tokenın kritik yoluna alma. En iyi uygun küçük grubu, birden fazla bağımsız grubu ve model sığmıyorsa aşama içi TP kullanan pipeline'ı karşılaştır. Mevcut iki rank sınırını aşan örnekler tasarım senaryosudur. Simülasyon, loopback ve fiziksel sonuçları ayır.

**Taslak doğrulaması** — Ana model önerileri sırayla doğrular. İlk ret noktasında kabul edilmemiş konumların KV yazımlarını geri alır. Doğrulanmamış tokenları istemciye göndermez. Sıfır kabul, tam kabul, ortada ret, EOS, bağlam sonu ve iptali sına. Greedy referans dizisi korunmalı. Olasılıksal seçim için ayrıca dağılım doğrulaması gerekir.

## 9. G — GPU üzerinde kesintisiz yürütme

**Uygulanan yol** — P0 uygun bir pencerenin tüm yerel katmanlarını tek komut gönderiminde çalıştırır. [RMSNorm ve residual](../../backends/vulkan/src/activation.wgsl) dahil birden fazla hesaplama geçişi vardır. Ara katmanlarda host okuması gerekmez. Pencere sonunda çıktı hazır olana kadar beklenir.

### G1 · Asenkron ölçüm

`--profile-position` birinci dizinin seçilen konumunu içeren gerçek yürütme penceresini izler. [Stage](../../crates/inference/examples/stage/capture.rs) her görev için dizi, konum ve fazı saklar. Tek gönderimin maliyeti satır sayısıyla çarpılmaz. [Vulkan](../../backends/vulkan/src/profile.rs) her gönderime özel sorgu sonuçlarını mevcut tamamlanma işçisinde okur. İptal edilen görevlerin sonuçları yeni kayda geçmez. CUDA olayları GPU akışında ölçülür. CPU projeksiyon süreleri `host_` önekiyle ayrılır.

| Alan | Yorum |
| --- | --- |
| `admission_ns`, `queue_ns`, `encode_ns`, `submit_ns` | Tampon kabulü, işe başlama, host çağrısı ve kuyruk gönderimi. İç içe geçen süreleri toplama. |
| `wait_ns`, `poll_ns`, `map_ns`, `ready_ns` | Sonucu tüketen görevin beklemesi, GPU işçisinin beklemesi, sonuç işleme ve görevin başlangıcından hazır olana kadar geçen süre. |
| `write_bytes`, `readback_bytes`, `copy_bytes`, `host_copy_bytes` | Host yükleme, staging okuması, açık GPU tampon kopyası ve host üzerindeki kopyalar. Staging okuması aynı zamanda GPU kopyası olabilir. |
| `mapped_in`, `mapped_out`, `external` | Eşlenmiş alan boyutu ve harici tampon kullanımı. Bunlar fiziksel veri trafiğini göstermez. |
| `operators` | İşlem, genişlik ve nanosaniye üçlüleri. Kopyalarda genişlik bayttır. Desteklenmeyen donanım zaman damgaları için kernel süresi üretilmez. |

### G1–G6 · Veriyi tüketileceği yerde tut

Aşağıdaki şema tensor paralelliğinde hedeflenen kesintisiz GPU zinciridir. J11 toplama ve residual adımını GPU'da çalıştırır. Genel projeksiyon yolunda sonraki normalizasyon host üzerinde başlar. Tek satırlı kalıcı tensor yolunda GPU üzerindedir. Şema bölünmüş attention içindir. Yerel attention ilk iletişim adımını kaldırır. P0'ın yerel zincirinde iki iletişim adımı da yoktur.

```text
GPU tamponu → RMSNorm → QKV → RoPE → KV yazımı → attention ve softmax
            → yerel çıkış projeksiyonu → iletişim tamponu → toplama
            → residual ve RMSNorm → gate/up → SwiGLU → down → iletişim tamponu
```

1. Her kenara üretici, tüketici, bellek türü, kopya baytı, tampon ömrü ve eşzamanlama süresi ekle. Fiziksel belleğin ortak olması kopyasız erişimi garanti etmez. Android'de eşlenmiş bellek, staging ve cihazda kalıcı tamponları aynı işte karşılaştır.
2. P0 kapsamasını rank başına `gpu_resident_layers / layers` ile izle. Pay ve payda satır-katman çiftlerini sayar. `gpu_resident_readbacks` pencere sonu sonuç erişimlerini gösterir. Eşlenmiş erişim de sayılabildiğinden bu sayaçtan fiziksel kopya baytı çıkarma.
3. [Sayfalı KV](../../backends/vulkan/src/pages.rs) için sıfırıncı ve son konum, farklı dizi uzunlukları, sayfa iadesi ve iptal sonrası yeniden kullanımı CPU referansıyla denetle.
4. G6'da toplama bitmeden normalizasyonu başlatma. Kuantize QKV ve gate/up birleşimlerinin mevcut hızlı yollarını koru. C bölümündeki kernel ve bellek deneylerini aynı ölçüm kaydında kullan.

### G7–G10 · GPU ve CPU beklemesini azalt

- GPU ilerlemesi ve tamamlanma bildirimleri ayrı yürütülür. `dag_resident_nodes` başarıyla tamamlanan kalıcı decoder düğümlerini sayar. Her düğüm bir pencereyi işler ve `gpu_resident_readbacks` bir artar. Dört yuvanın kullanılması dört pencerenin eşzamanlı çalıştığını kanıtlamaz. C4 ölçümü açık.
- Dört yuvalı havuzda GPU tamamlanmasını, tüketici ömrünü ve TLS yazımının son referansı bırakmasını ayrı izle. Yuva bekleme süresini GPU yürütme süresinden ayır.
- Tekrar kullanılabilir pipeline, bind group ve kaynak yerleşimlerini biçime göre önbellekle. wgpu'da gönderilmiş komut tamponunu ikinci kez göndermeye çalışma. Komut kaydı hâlâ baskınsa native Vulkan komut havuzu, tekrar kullanılabilir kayıt ve timeline semaphore prototipini ayrı ölç.
- G8 yolunda tek rank, tek paketli çıktı matrisi, tüm satırlarda tahmin ve `satır × sözlük ≤ 65536` koşullarında yalnızca token kimliği ve skor okunabilir (8 bayt/satır). 32.000 sözcük için bir ve iki satır sığar. Üç ve dört satırda alternatif seçim yoluna dönülür. Pipeline son rankı tam aktivasyonu geri gönderir.
- G9 için çevrimiçi softmax kararlılığını büyük skorlar, maske ve eksik son blokla sına.

## 10. H — Collective iletişim katmanı

[Taşıma katmanını](../../crates/transport/src/matrix.rs) koruyarak model yürütme, collective algoritması ve fiziksel bağlantı seçimini ayır. H1 için önerilen sınır aşağıdadır. Adlar taslak arayüzleri gösterir.

```text
Theta inference → collective planı → asenkron işlem tutamacı → tamamlanma olayı
                         ↓
       Send / Receive / Broadcast / Reduce / AllReduce
                   ReduceScatter / AllGather
                         ↓
             TCP + mTLS → seçilmiş ağ arayüzü
```

**H1 ve H8 için bağlantı grafiği** — Her yönlü kenarda iki uç, arayüz, rota, desteklenen taşıma, yük boyutuna göre gecikme ve bant genişliği, kayıp ve son doğrulama zamanı bulunsun. Aynı cihaz çifti için USB ve Wi-Fi ayrı kenarlardır. Rota değişince ilgili maliyet kaydını geçersiz kıl. Eski epoch içindeki katkıları yeni rotayla karıştırma.

H1 önce aynı süreçteki test taşımasını ve mevcut TCP/mTLS yolunu aynı sözleşmeyle çalıştırsın. H8 algoritmayı bağlantıdan ayrı seçsin. İki cihazda doğrudan karşılıklı değişimi referans al. Çok cihazlı adaylarda gerekli tüm kenarları doğrula. J16 için iki uçta donanım, bellek kaydı ve aktarım testi geçmeden RDMA seçeneğini açma. Desteksiz cihazda doğrulanmış TCP yolunu ve geri dönüş nedenini göster.

**H1–H5.** Her çağrı grup, epoch, dizi, işlem, veri türü, şekil ve tampon sahipliğini taşısın. İşlem gönderilince scheduler bağımsız işi seçebilsin. Yalnızca sonucu tüketen görev tamamlanma olayını beklesin. Gecikmiş mesajı yeni isteğe bağlama. İptal ve hata davranışını aynı test paketiyle her algoritmada doğrula.

| Aday | İlk deney | Ölçülecek risk |
| --- | --- | --- |
| Doğrudan değişim | İki cihaz, 8 KiB | Gönderme ve eş beklemesi |
| Halka, ReduceScatter + AllGather | Artan mesaj boyutu ve grup sayısı | Fazladan ağ turları ve son kısmi dilim |
| Ağaç ve recursive doubling | Küçük mesaj ve çoklu eş | Yavaş dal ve eşleşme maliyeti |
| Merkezi toplama | PC üzerinden yıldız topolojisi | PC kuyrukları ve çift yönlü trafik |
| Hiyerarşik toplama | Hızlı alt gruplar ve yavaş gruplar arası bağlantı | Grup sınırı ve ortak Wi-Fi çekişmesi |

**H5 uygulaması** — [Kodlayıcı](../../crates/transport/src/activation.rs) varsayılan FP32 yolunu korur. `--activation auto` her blokta göreli L2 hatası en fazla %0,5 olacak şekilde ölçekli INT8, FP16 ve BF16 dener. Hiçbiri uygun değilse FP32 gönderir. Sabit sıkıştırma kipleri bu hata sınırını uygulamaz. [TCP katmanı](../../crates/transport/src/matrix.rs) tür ve uzunluğu denetler. Tensor toplamında gönderen de kendi katkısını aynı baytlardan açar. `activation_tx` biçim başına blok sayısını, yükü ve FP32 karşılığını bildirir. Kayıplı aktarımın logit ve token sapması ile dönüştürme maliyeti için kabul ölçümü açık.

### H6–H8 · Bağlantı ve algoritmayı birlikte değerlendir

| Öncelik | Veri yolu | Doğrulama |
| --- | --- | --- |
| 🔴 | Mevcut Wi-Fi TCP, USB tethering, USB-C Ethernet ve doğrudan kablolu Ethernet | Aynı TCP/mTLS oturumu ayarları, model, dilim, MTU kaydı ve güç koşullarıyla A3 ve A2'yi tekrarla |
| 🟠 | Wi-Fi Direct, Wi-Fi 6E/7, Android USB bulk | Donanım ve sürücü desteğini kontrol et. USB bulk için ayrı çerçeveleme, kimlik doğrulama ve akış kontrolü maliyetini yaz |
| 🟡 | Uygun PC'lerde RDMA, Thunderbolt RDMA destekli Mac worker | Donanım varsa taşıma prototipi kur. Metal hesaplama adaptörünü ayrı deneyde değerlendir |

**H6 rota desteği** — [USB keşfi](../../theta_model/usb.py) PC ile bir veya birkaç Android, iki telefon ve yalnızca aktarım yapan Linux PC yollarını ayırır. Her uç için iki yönlü adres ve rota doğrulaması gerekir. Aşağıdaki eski fiziksel sonuçlar TCP geçişine ait değildir.

#### USB-C ile iki GPU

Linux PC'de Radeon ve Android'de Adreno 810 aynı TinyLlama Q4_K_M isteğini Vulkan üzerinde yürüttü. ADB model parçalarını ve geçici süreçleri yönetti. İki yönlü rota sorguları, iki uçtaki `usb_bound`, QUIC sayaçları ve PC'nin USB ağ arayüzündeki çift yönlü trafik veri yolunu doğruladı. Android doğrudan arayüz sayaçlarına erişim vermedi.

| Kontrol | Fiziksel cihaz sonucu |
| --- | --- |
| H5 · Adaptif aktarım | Her iki yönde tüm bloklar FP16 seçildi. INT8, BF16 ve FP32'ye dönüş bu koşuda gözlenmedi. |
| H6 · USB paylaşımı | İki rank aynı USB alt ağındaki adreslere bağlandı. Her isteğin ardından rota yeniden doğrulandı. |
| J11 · GPU toplaması | İki rankta da `gpu_reductions == all_reduce == layers`. Android'de tüm toplamalar AHardwareBuffer kullandı. |
| Çıktı tutarlılığı | Üç tekrarda token kimlikleri eşleşti. Bu kontrol FP32 referansına karşı kalite değerlendirmesini tamamlamaz. |

**Tekrarlama yöntemi** — Güncel release stage ikilileriyle `--usb-tether --tensor --tensor-sync ffn --activation auto --backends vulkan:0,vulkan:0 --window 1 --context 128 --memory 1536,1536 --thermal off` kullan. Aynı oturumda `a` istemiyle iki tokenlık ısınmayı dışarıda bırak. Ardından üç kez 32 token üret. Her istekte iki giriş konumu ve 31 ek üretim konumu için rank başına `33 × 22 = 726` toplama beklenir. İki rankın sayaçlarını toplama. İlk tokendan sonraki 31 aralığı ve ilk token beklemesi dahil istek hızını ayrı raporla. Model yükleme ve otomatik kalibrasyon ölçüm dışında tutuldu.

**Yorum** — FP16 ve 22 tur ile iki yönlü aktivasyon yükü konum başına 176 KiB olur. Klasik 44 tur ve FP32 için hesaplanan 704 KiB'a göre %75 azalma yalnızca aktivasyon yükünü kapsar. Ağ başlıkları, onaylar ve yeniden iletimler ayrıca sayılır. İlk sürümde tek telefon, Wi-Fi ve USB karşılaştırıldı. Kalıcı tensor ve katman grubu yollarında USB sonuçlarını tek Radeon ve tek telefonla karşılaştır. Yeni sürümde Wi-Fi ve CPU toplamasıyla kontrollü karşılaştırma açık. Fiziksel hız kayıtlarını ve ham izleri depo dışında sakla.

ADB'nin bağlı olması verinin USB'den gittiğini kanıtlamaz. Her iki uçta seçilen IP, rota ve arayüz bayt farklarını doğrula. PC üzerinden USB yönlendirmesi kullanılırsa PC'nin model hesaplamasına katılmadığını ve aktarma yükünü kaydet. Desteklenmeyen bağlantıyı ölçülmüş gibi raporlama.

H8 cihaz grubunu B4, bölümlemeyi B3 ile değerlendirir. Doğrudan yol, merkezden iletim ve PC üzerinden iki atlama farklı maliyetlere sahiptir. Doğrulanmamış USB rotası kabul edilmez. Kopmada yeni kimliklerle tekrar bağlanılır. Uygulanabilir aday yoksa istek durur.

## 11. I — Prefill ve decode için ayrı planlar

**I1–I2.** A2'deki beş tokenlık istem kısa decode referansıdır. Uzun istemlerde komut satırı, tokenizasyon, model yükleme, kuyruk, prefill, ilk seçim, ilk teslim ve sonraki token sürelerini ayrı kaydet. Giriş sayısını tokenizer sonrasında, özel tokenlar dahil doğrula.

| Giriş tokenı | Hedef çıktı | Amaç |
| ---: | ---: | --- |
| 5 | 100 | Kısa istem, önceki deneyle karşılaştırma |
| 128 | 100 | Kısa sohbet |
| 512 | 100 | Genel API isteği |
| 1.024 | 100 | Kod üretimi |
| 2.048 | 100 | Uzun bağlam |
| 4.096 | 100 | Uzun dosya analizi |

Bağlam bütçesi en az giriş ve hedef çıktı toplamını karşılamalı. A2'nin 128 konum ayarını tüm matrise uygulama. Modelin doğal sınırını veya cihaz bütçesini aşan satırı atla. Uygun başka model kullanılırsa ayrı seri aç. EOS erken gelirse gerçek uzunluğu kaydet.

**I3–I4.** Prefill'de E3 ile parça boyutunu tarayarak çok satırlı GEMM dene. İkinci pipeline aşaması k parçasını işlerken birinci aşama k+1'i başlatsın. Tek parçalı ve çok parçalı koşularda aşama boşluklarını ölç. Decode'da batch 1 için kuantize GEMV, çoklu isteklerde E4 ile GEMM karşılaştır. Hesaplama veya bellek sınırını cihaz sayaçları ve mikro testlerle belirle.

**I5–I7.** Önce ağırlıkları taşımadan kernel, batch ve kuyruk önceliğini değiştir. Ardından farklı cihaz gruplarını dene. I6'da her KV parçası için model ve plan sürümü, dizi, katman, head aralığı, konum, biçim ve bütünlük bilgisini doğrula. Yeni sahip onaylayana kadar eski KV'yi koru. Yarım aktarımda eski planı sürdür veya güvenli yeniden başlat. İki grubun aynı konumu yayınlamasını engelle.

```text
tahmini yanıt süresi = kuyruk + prefill ve ilk seçim + plan geçişi
                      + kalan çıktı sayısı × ortalama decode adımı
```

Taşıma ilk seçimden önceyse maliyetini TTFT'ye de yansıt. Örtüşen süreleri iki kez sayma. Çift planı yalnızca geçiş dahil ölçülen fayda hedef gecikmeyi ve bellek sınırını karşılıyorsa seç.

### Ayrı CPU gruplarında işlevsel doğrulama

```sh
./theta model run MODEL.gguf --backends cpu --phase-split 2,1 --window 2 --prompt "Bir varmış" --tokens 4
```

`--phase-split` iki ayrı yerel CPU grubunu aynı anda hazır tutar. İlk sayı prefill rank sayısı, ikincisi decode rank sayısıdır. Prefill ilk tokenı seçer. Decode, KV’yi kendi katman dağılımına alıp ilk tokendan devam eder. Ayrı isteklerin prefill ve decode işleri bağımsız ilerleyebilir. Bu yol özel komut satırı oturumunda çalışır.

Her F32 katman dosyası aktarım kimliği, GGUF ve kaynak manifest özetleri, istem ve ilk token, konum, KV geometrisi, katman kimliği ve SHA-256 ile doğrulanır. Dosyalar yerel özel dizinde atomik olarak yayımlanır. Decode tamamlanana kadar kaynak snapshot korunur. Eksik, bozuk veya yanlış kaynaktan gelen dosyada decode sonucu yayımlanmadan istek kaynak grupta yeniden yürütülür.

İki CPU rank’tan bire ve birden ikiye aktarım aynı tek grup tokenlarını verdi. Yanlış manifest, kesik dosya ve özet uyuşmazlığında kaynak gruba dönüş sınandı. Grup seçimi açık parametreyle yapılır. Ağ üzerinden KV devri, GPU KV biçimleri, otomatik faz seçimi ve tek grupla performans karşılaştırması açık. [İşlevsel testler](../../tests/test_native_model.py)

## 12. J — Bellek mimarisi ve sıfır kopyalı veri yolları

**Hedef** — Bir operatörün çıktısını aynı cihazdaki sonraki tüketiciye mümkünse aynı bellek bölgesinden ver. CPU erişimi, ek tahsis ve beklemeyi ayrı ölç. Her veri yolu için hangi kopyanın kaldırıldığını belirt. Ortak fiziksel RAM, uygulama içinde kopyasız erişim ve cihazlar arası RDMA ayrı yeteneklerdir.

### J1–J3 ve J14 · Mobil bellek bütçesi

**Uygulama durumu** — [Flutter](../../apps/mobile/lib/main.dart) ve [WorkerService](../../apps/mobile/android/app/src/main/kotlin/local/infer/worker/WorkerService.kt) otomatik ve manuel tavanları destekliyor. [MemoryLedger](../../apps/mobile/android/app/src/main/kotlin/local/infer/worker/MemoryLedger.kt), [ModelStage](../../apps/mobile/android/app/src/main/kotlin/local/infer/worker/ModelStage.kt) ve [Rust FFI](../../crates/mobile-ffi/src/lib.rs) aynı oturumun rezervasyonlarını izliyor. APK için alt sınır 32 MiB, üst sınır cihazın toplam RAM'i. Çalışma anındaki etkin bütçe daha düşük olabilir. Geçici ADB süreçleri ayrı CLI bütçesi kullanır. [Yeni oturum biçimi ve bellek politikası](../../apps/mobile/README.md#theta-bellek-bütçesi) istemci ve APK'nın birlikte güncellenmesini gerektirir.

**Kalan doğrulama** — 32, 512, 513 ve 1.024 MiB, yarış, kota iadesi ve düşük bellek için [JVM testi](../../apps/mobile/test/MemoryLedgerTest.kt) var. 512 MiB üstü fiziksel APK oturumu, cihazda gerçek bellek baskısı ve Vulkan heap bütçesinin sorgulanması açık. Çalışma alanı ve sürücü maliyeti tahminidir.

1. **J2** — Arayüzde “Theta bellek bütçesi” adıyla otomatik ve manuel seçim sun. Toplam RAM, tahmini kullanılabilir alan, önerilen bütçe, kullanıcı tavanı, etkin tavan, kullanım ve kısıtlama gerekçesini göster. Eski kayıtlı değeri kullanıcı onayı olmadan büyütme.
2. **J3** — Model ağırlıkları, KV, aktivasyonlar, GPU çalışma alanı, TX/RX ve diğer giderler için ayrı hesap tut. Model süreci ve worker aynı bütçeden atomik rezervasyon alsın. Aynı fiziksel paylaşımı iki kere sayma. Aktarım havuzunu mesaj boyutu ve uçuşta izin verilen iş sayısına göre boyutlandır. Kullanıcı tavanını artırmak protokoldeki mesaj sınırlarını değiştirmez.
3. **J14** — Android bellek baskısında yeni iş kabulünü yavaşlat, boş havuzları küçült, yeni batch ve bağlam taleplerini sınırla. Aktif KV veya uçuşta olan tamponu silme. Güvenli devam mümkün değilse isteği kontrollü kapat, kaynakları iade et ve ilk hata nedenini bildir.
4. **J1** — Bu korumalar doğrulandıktan sonra sabit üst sınırı bütün katmanlarda birlikte kaldır. MiB→bayt dönüşümünde taşmayı, FFI türlerini ve tek rezervasyon sınırlarını denetle. Çok büyük talepleri körlemesine tahsis etme. APK ve ADB girişlerini ayrı test et.

**Yeni tahsis kararı** — Kalan kullanıcı kotası ile Android'in ek tahsis için tahmini güvenli alanından küçük olanı kullan. Sistem alanını hesaplarken güncel kullanılabilir bellekten düşük bellek eşiğini ve ek güvenlik payını doyumlu çıkar. Mevcut kullanımı güncel boş bellekten tekrar düşme. GPU tahsisinde destekleniyorsa ilgili Vulkan heap'inin kalan bütçesini de uygula. Telemetri yoksa muhafazakâr profile dön. Bütçe tahminleri gerçek tahsis hatalarını ele alma gereğini ortadan kaldırmaz.

**Sınır testleri** — 32, 512, 513 ve 1.024 MiB, sıfır, taşan değer, düşük bellek ve eşzamanlı model + ağ talepleri. Büyük değerleri önce sahte kapasiteyle test et. Fiziksel cihazda sadece güvenli bulunan bütçeleri dene. Eski istemciyle kapasite uyuşmazlığı açıkça raporlanmalı.

### J4–J8 ve J13 · Tensor sahipliği ve CPU–GPU paylaşımı

[Arena ve TensorHandle](../../crates/tensor/src/arena.rs) CPU üzerinde hizalı alt tahsis ve nesil doğrulaması sağlar. İki rank tensor yolunda istek başına RX alanı yeniden kullanılır. Kalıcı Vulkan zincirinde yuva ömrünü ayrı bir havuz yönetir. Tüm backend'ler için ortak bütçe ve tutamaç geçişi hâlâ açıktır.

- **J6–J7** — `MAPPABLE_PRIMARY_BUFFERS` desteğiyle standart halka CPU erişimi ile GPU erişimi arasında eşlemeyi değiştirir. Destek yoksa ayrı depolama ve kopyalı yol kullanılır.
- **J8** — Aynı süreçte AHardwareBuffer BLOB içe aktarımı için eşleme desteğine ek olarak Vulkan 1.1+, `VK_ANDROID_external_memory_android_hardware_buffer`, `VK_EXT_queue_family_foreign` ve uygun CPU okuma/yazma ile GPU veri tamponu kullanımı aranır. Bellek `HOST_VISIBLE` ve `HOST_COHERENT` olmalıdır. `HOST_CACHED` tercih edilir. Kalıcı eşleme, GPU → host bariyeri ve fence ile korunur. İçe aktarma başarısızsa standart halka denenir. Süreçler arası paylaşım uygulanmadı.
- **J13** — Üretici, bekleyen sonuç ve ağ referansları bitmeden yuva serbest kalmaz. [Vulkan testleri](../../backends/vulkan/src/attention.rs) uçuşta ve henüz tüketilmemiş sonuçları kapsar. Dolu havuzda yuva bekleme sınırı 30 saniyedir.

### J9–J11 · Ağ verisini doğrudan tüketme

- **J9** — [MatrixLink](../../crates/transport/src/matrix.rs) ile `receive_into()` gelen pipeline satırını önceden ayrılmış FP32 hedefe okur. Ara rankta bu hedef eşlenmiş yuva olabilir. Rank 0 son sonucu tekrar kullanılan host vektörüne alır. Başlık, boyut, sıra ve değer doğrulamaları korunur.
- **J10** — Little-endian `send_owned` ve `send_shared` yolları sahipli veriyi ödünç dilimler halinde TLS yazıcısına verir. Kısmi yazımda imleç ilerletilir. Eşlenmiş bellek son kullanıcıdan ve GPU tamamlanmasından önce havuza dönmez.
- **J11 uygulandı** — İki ranklı tensor planında [DAG](../../crates/inference/examples/stage/dag.rs) her uygun attention ve FFN projeksiyonunun GPU okuma tamponunu toplama için saklar. Toplu sonuçta her satır kendi ofsetini kullanır. [Vulkan](../../backends/vulkan/src/reduction.rs) karşı rankın katkısını dört yuvalı RX havuzunda alır. `receive_into()` kimlik, adım, blok sırası, uzunluk, sonlu değer ve akış sonunu doğruladıktan sonra [kernel](../../backends/vulkan/src/reduction.wgsl) aynı yuvaya `residual + (yerel + uzak)` yazar. Hatalı alımda GPU işi gönderilmez. DAG, sonuç tamamlanıp doğrulanınca bir sonraki düğümü serbest bırakır.

**Kalıcı tensor yolu** — Tek satırlı, izsiz, yerel attention kullanan Vulkan yürütmesinde [tensor adımı](../../backends/vulkan/src/activation/tensor.rs) residual ve yuvarlanmış yerel katkıyı ayrı yuvalarda tutar. [Shader](../../backends/vulkan/src/activation/tensor.wgsl) GPU üzerinde INT8, FP16, BF16 veya FP32 biçimini seçip ağ yükünü hazırlar. Gönderici aynı bitlerden yerel katkıyı oluşturur. Alıcı `receive_encoded` ile tek blokluk yükü doğrudan eşlenmiş yuvaya okur. Tür, uzunluk, sıra, sonluluk ve akış sonu doğrulanınca GPU sıkıştırılmış veriyi açar ve toplama ile sonraki RMSNorm'u aynı komut gönderiminde çalıştırır. Son katmandan sonra tam sonuç hosta döner. KV imleçleri başarılı tamamlanmadan ilerletilmez.

Bu yol 8–4096 elemanlı, dördün katı genişlikte uyumlu projeksiyonlar ister. Uyumlu tek satırlı zincirde kodlayıcı paylaşımlı TX yuvasına yazar. TCP aynı aralığın sahipliğini alır. `tensor_resident_layers` bu yoldaki satır-katman sayısıdır. `gpu_resident_readbacks` son aktivasyonu sayar, ağ katkılarının sayısını vermez. Çok satırlı tensor pencereleri genel projeksiyon yolunu kullanır. Katman grupları yerel P0 zincirini ve grup sınırında pipeline kodlayıcısını kullanır.

**Genel J11 yolunun sınırları** — Eşlenebilir Vulkan belleği, uygun satır hizalaması, yeterli bütçe ve GPU'da saklanabilen projeksiyon gerekir. `--reduce-block` parçalı CPU yolunu seçer. Konum izi, CPU backend'i ve desteklenmeyen projeksiyonlar CPU toplamasını kullanır. Yerel katkı ağ için hosta okunur, FP32 aktarımında GPU toplaması için yeniden yüklenmez. Sıkıştırılan katkı açıldıktan sonra GPU'ya tekrar yazılır. Residual GPU'ya yazılır ve toplam bir sonraki host işlemi için okunur. Bu yol P0'ın tüm katmanları kapsayan zincirinden bağımsızdır.

**J11 doğrulaması** — `gpu_reductions` tamamlanmış GPU toplamalarını, `gpu_ahb_reductions` bunların Android donanım tamponu kullanan alt kümesini sayar. Kapsamı rank başına `gpu_reductions / all_reduce` ile izle. Tam kapsamada her satır-katman çifti için yerel attention ile bir, bölünmüş attention ile iki toplama gerçekleşir. [Vulkan testi](../../backends/vulkan/src/attention.rs) ters sıradaki satırları FP32 referansıyla karşılaştırır ve eski tahsisleri reddeder. [Taşıma testleri](../../crates/transport/src/matrix.rs) eksik, geç ve yinelenen katkıları denetler. Performans karşılaştırması açık.

**Yolu doğrulama** — [Entegrasyon testlerinde](../../tests/test_native_model.py) `gpu_shared_slots` dört yuvanın pencere dağılımını, `gpu_ahb_windows` Android donanım tamponu kullanan pencere sayısını gösterir. `gpu_shared_rx` ve `gpu_shared_tx` satır sayar. `tcp_owned_tx` paylaşımlı gönderimlerin sahiplik devredilen alt kümesidir. `gpu_resident_tokens` değerini tüm dizilerdeki üretilen tokenlarla karşılaştır. GPU bekleme, gönderim ve ileri geçiş süreleri iç içe olabilir. Süreleri toplama.

### J12, J15 ve J16 · Karar deneyleri

| Deney | Karşılaştırma | Karar kuralı |
| --- | --- | --- |
| J12 | wgpu ve Rust ash ile aynı kuantize matvec, paylaşımlı tampon, submission ve GPU tamamlanma deneyi | Yerel prototip avantajını gerçek token gecikmesinde doğrula. Desteklenmeyen özellikler için wgpu yolunu koru |
| J15 | Değişken bağlam, erken EOS, iptal ve tekrarlı model yüklemede tepe bellek, iç israf, en büyük boş blok ve tahsis gecikmesi | Sızıntıyı parçalanmadan ayır. Gerçek sürücü verisi ile uygulama havuzu ölçümünü etiketle |
| J16 | Uyumlu PC'de RDMA, uygun NVIDIA sisteminde GPUDirect RDMA, destekli Mac'te Thunderbolt RDMA ve TCP referansı | Donanım, sürücü, bellek kaydı, erişim yetkisi ve güvenli bağlantı kapanışını doğrula. Wi-Fi üzerinden uygulama kopyalarının azalmasını RDMA olarak raporlama |

**Kabul kaydı** — G1 referansına göre token başına CPU↔GPU geçiş sayısı, iki yönde bayt, host bekleme süresi, ağ paketleme kopyaları, tahsis sayısı, p95 ve tepe belleği birlikte yaz. Sıfır kopya ifadesini yalnızca ölçülen üretici–tüketici sınırı için kullan. Aynı model, giriş, token dizisi ve hata testleriyle doğrula.

### J17 · Model dilimlerinin yeniden kullanımı

[Plan oluştururken](../../theta_model/plan.py) üretilen dilim özetini [Android dağıtımında](../../theta_model/runtime.py) sorgula. Model özeti, ağırlık biçimi, dilim aralıkları ve paketleme sürümü aynıysa cihazdaki dosyanın boyutunu ve özetini doğrula. Eksik dosyayı geçici ada aktar, doğrulandıktan sonra atomik olarak yayımla. Oturum anahtarları, sertifikalar ve KV verisi bu önbelleğe girmez. Disk kotası dolduğunda açık oturumun kullandığı dilimi silme. Kazancı yükleme süresi ve gönderilen ağırlık baytlarıyla değerlendir.

## 13. K — İki Android cihazda asenkron tensor paralelliği

**Hedef** — Tek dizide bir sonraki tokenın hazır olma süresini kısalt. İlk hedef iki Android telefon. Tablet yok. PC yalnızca yönetim ve ölçüm yapar, model ağırlığı çalıştırmaz. İki süreç doğrudan haberleşir. PC üzerinden yönlendirme gerekiyorsa bunu ayrı bir topoloji olarak kaydet. İki telefonda da GPU referans yolu kalır. [Backend seçicisinde](../../crates/device/src/lib.rs) bugün CPU, Vulkan ve CUDA var. [Oturum testi](../../crates/inference/src/session.rs) NPU adını reddediyor. QNN/Hexagon ve GPU–NPU paylaşımı bu bölümün geliştirme hedefidir.

### İş bölümü ve zorunlu bağımlılıklar

Her cihaz attention ve KV geçmişini yerel tutar. Aynı FFN kanal aralığı gate/up satırlarına ve down sütunlarına uygulanır. İki cihazın dilimleri kesişmez ve birleşimleri tüm kanalları örter. Her cihaz kendi down sonucunu üretir. Karşılıklı katkılar doğrulanınca her cihaz aynı toplamı kendi residual akışına **bir kez** ekler. Farklı aritmetik kullanan cihazlarda yerel attention sapmasını ayrıca izle.

```text
Her rank, konum t ve katman L
  GPU  RMSNorm → attention + KV → residual → RMSNorm
                                               ↓ hazır olayı
  GPU veya NPU                    gate/up → SwiGLU → down
                                               ↓
  TX                              kodla → sahipli gönderim → son referans
                                    ↓ aynı bitlerden yerel katkı
  RX   eşe ait yuvayı ayır → al → doğrula ──→ GPU toplama + residual
                                                        ↓
                                         L+1 RMSNorm veya çıktı
```

- **Mevcut K2 adımı** [Tek satırlı Vulkan FFN döngüsü](../../crates/inference/examples/stage/dag.rs) GPU gönderiminden sonra eşin kodlanmış katkısını almayı yerel GPU sonucu ve TX ile eşzamanlı yürütür. Aynı adımda tek okuyucu vardır. Yerel gönderim ile doğrulanmış RX birlikte bitmeden sonraki adıma geçilmez. Son okuma adımında ağ alımı açılmaz. Hata istek yürütmesini durdurur. KV imleçleri başarılı tamamlanmada ilerler.
- **Sayaçlar.** `tensor_rx_early` yerel GPU sonucunun gözlenmesinden önce tamamen doğrulanan RX sayısıdır. Payda `tensor_resident_layers`. Sıfır, kısmi örtüşmeyi dışlamaz. Bu yolda `gpu_wait_ns` yerel sonucun gözlenmesine kadar geçen süreyi, `transfer_wait_ns` ardından açıkta kalan TX/RX süresini kapsar. Yuva hazırlığı bu ilk süreye girebilir. Bunlar saf kernel ve hat süreleri değildir.
- **Sonraki adım.** TX verisini değişmez bağımsız bir tutamaçta sakla. TX için kredi ve sıra garantisi alındığında yerel ve uzak katkıları hazır olan toplamayı gönderim kuyruğunun boşalmasından ayır. İletim başarısızsa ilgili epoch'u iptal et. Doğrulanmamış tokenı yayınlama. Dolu halkada yalnız ilgili üreticiyi durdur. Bir sonraki katmanın aynı diziye ait attention hesabı toplamayı atlayamaz.

### Sıfır kopyanın sınırı ve tampon sözleşmesi

**Kabul sınırı** model ısındıktan sonra aynı cihazdaki operatörler arasında ara aktivasyonun gereksiz kopyalanmaması ve aktarım için ek uygulama tamponuna taşınmamasıdır. Kodlama yeni bir gösterim üretir, onun maliyetini ayrıca say. Aynı fiziksel tahsisi kullandığı gösterilemeyen sürücü veya ağ içi adımları bilinmiyor olarak kaydet. USB paylaşımı ve Wi-Fi üzerindeki TCP için uçtan uca RDMA iddiası yoktur.

| Geçiş | Bugün | Hedef ve geri dönüş |
| --- | --- | --- |
| GPU → GPU | Uyumlu yerel zincirde ara değerler GPU'da | Operatörler arasında host okuması ve ek tampon kopyası sıfır. Desteklenmeyen şekli gerekçesiyle raporla |
| GPU → NPU → GPU | Backend yok | Aynı AHardwareBuffer tahsisini iki tarafa bir kez kaydet. Veri düzeni, tür, hizalama, erişim ve fence aktarımı doğrulanamazsa FFN'i Vulkan'da tut |
| Tensor GPU → TCP | Vulkan paylaşımlı TX veya sahipli FP32 satır görünümü | Eşleme desteklenmiyorsa okuma havuzu ve CPU dönüşümü kullanılır |
| TCP → GPU | `receive_encoded` tek blokta eşlenmiş RX yuvasına yazar | Çok blokta ofset, kapsam, FIN ve sonluluk doğrulaması. Eksik blokta sonucu görünür kılma |
| Son katman → seçim | Kalıcı FFN yolunda CPU eşlenmiş satırı doğrudan okur | Uyumlu yerel head için norm, projeksiyon ve argmax GPU'da. Yalnız kimlik ve gerekiyorsa skor oku. Dağıtık head aktivasyon aktarımını ayrıca say |

**CUDA ve alternatif yollar.** [CUDA eşlemesi](../../backends/cuda/src/driver/mapped.rs) giriş dilimini ve sonuç vektörünü çağrı boyunca kaydeder. FFN ara değeri cihazda kalır. Sürücü eşlemeyi reddederse kullanılabilirlik için cihaz tamponlarına dönülür. Ağırlıkların VRAM yüklemesi korunur. Kayıt ve PCIe erişimi maliyetlidir. Sıfır açık kopya sayacı tek başına hızlanma kanıtı sağlamaz.

[TCP aktarımı](../../crates/transport/src/matrix.rs) FP32 ara rank geçişinde doğrulanan RX yuvasını gönderim için yeniden kullanır. FP16, BF16 ve INT8 alımı hedef satırda açılır. Kayıplı kodlamanın yerel aynası ve TLS tamponları ayrıca hesaba katılır.

**Ömür.** Her yön ve çalışma alanı için başlangıçta dört yuva kullan. TX, RX ve residual aynı anda yazılabilir bir aralığı paylaşamaz. J3 bütçesine fiziksel tahsisi bir kez yaz. Tutamaçta havuz, yuva, nesil, ofset, uzunluk, veri türü, düzen ve son üretici olayı bulunur. İletişim anahtarına plan özeti, epoch, dizi, KV konumu, katman, işlem, kaynak rank ve blok sırası bağlanır. Mevcut tel biçiminde eksik alanlar için sürüm ve yetenek uzlaşması gerekir.

```text
Boş → tek yazıcı → üretici tamamlandı → salt okunur tüketiciler → boş
                    ↘ iptal → yeni erişimi kapat → son tüketiciyi bekle → nesli artır
```

GPU ve NPU tamamlanması, görünürlük ve erişim devri ayrı koşullardır. Uyumlu dış fence yoksa olay beklemesini ayrı sınırlı kuyrukta yap veya paylaşımı kapat. CPU erişiminde gerekli eşleme ve önbellek işlemlerini uygula. TLS yazımı son referansı bırakmadan TX'i geri verme. Zaman aşımı tek başına yeniden kullanım izni vermez. Geç bildirim yeni nesle dokunamaz. Kapanışta önce yeni işleri kes, uçuşta olan işleri bitir veya güvenle iptal et, sonra kayıtları ve tahsisleri bırak.

### K2–K3 · Gönderim ile toplamanın bağımlılıklarını ayırma

[Tensor zinciri](../../backends/vulkan/src/activation/tensor.rs) kodlama ve yerel katkıyı aynı dispatch içinde bağımsız hedeflere yazar. Taşıma katmanı eşlenmiş TX görünümünü son referansa kadar tutar. [Tam TP](../../backends/vulkan/src/reduction.rs) uyumlu paketli projeksiyonda aynı sahiplik modelini kullanır. Dolu TX halkasında sınırlı okuma havuzuna döner. [Yerel testler](../../tests/test_calibration.py) iki rankta FP32 prefill ve decode katmanlarında açık kopya, host kopyası ve ara okuma sayaçlarını denetler. Son logits, yükleme, sürücü ve TCP içi işlemler bu kabulün dışındadır.

Önceki yol için D = 2048, 22 katman ve FP16 için koddan türetilen yaklaşık kopya bütçesi rank başına bir decode konumunda şöyledir.

| İşlem | Önceki açık kopya | Paylaşımlı Vulkan yolu |
| --- | ---: | --- |
| Yerel katkıyı saklama | 176 KiB | Shader yuvarlanmış yerel katkıyı doğrudan reduction yuvasına yazıyor |
| Kodlanmış çıktıyı okuma tamponuna taşıma | 176 KiB + 88 B | Uyumlu cihazda shader doğrudan paylaşımlı TX yuvasına yazıyor |
| Quinn yükünü oluşturma | 88 KiB | Quinn doğrulanmış aralığı sahipli görünümle alıyor |

Önceki yolda toplam yaklaşık 440 KiB ek kopya vardı. Bu hesap son aktivasyonu, sürücü içi hareketleri ve ağ trafiğini dışarıda bırakır. FP16 için tek yöndeki 88 KiB ağ yükü, kopyalar kaldırıldığında da taşınır.

```text
GPU kodlama ─┬─ yerel katkı hazır ─────────┐
             └─ TX sırası ve kredi alındı ─┼─ GPU toplama → sonraki katman
RX doğrulandı ─────────────────────────────┘
TX gönderimi → son ağ referansı bırakıldı → yalnız TX yuvasını iade et
```

K2 için sınama sırasında TX kabul edildikten sonra tamamlanmasını geciktir. Yerel katkı ve RX hazırsa toplama ilerlemeli, TX yuvası yeniden yazılmamalı. TX hatasında yeni iş kabulünü kes, ilgili epoch'u iptal et ve doğrulanmamış KV ya da tokenı yayımlama. Bozuk FIN, ters sırada tamamlanma, dört dolu yuva ve iptal sonrasında referans sayısını denetle. K3 kabulünde üç kopya sayacını, açıkta kalan beklemeyi ve geri dönüş nedenini ayrı raporla.

### Senkronizasyon ve iletişim bütçesi

1. **Tur sayısı.** TinyLlama'da tam TP 44, tüm FFN'leri paylaşan yerel attention 22 karşılıklı toplama gerektirir. Bunlara token onayları dahil değildir. Aynı matematikle 22'nin altına inmek için bazı FFN'leri iki cihazda da tam çalıştırmayı dene. İki rankta tam ağırlığı ve bütçesi bulunan `r` katman için `22 − r` tur kalır. Tek cihazda hesaplayıp diğerine sonucu yayınlamak hâlâ iletişim gerektirir. Karışık planda sayısal sapma veya bellek sınırı aşılırsa eski plana dön.
2. **Kritik yol.** Her katman için iki rankın yerel attention, FFN, dönüşüm ve kuyruk maliyetini tahmin et. Paylaşılan katmanın maliyeti geç biten rankın süresi artı örtüşmeyen iletişim ve reduction süresidir. Tam çoğaltmanın maliyeti daha yavaş tam FFN yoludur. Birikimli ağırlık, KV ve uçuşta tampon bütçeleri içinde toplam gecikmeyi en aza indir. Tekil aşama p95 değerlerini toplamak yerine uçtan uca dağılımı doğrula.
3. **Bayt ve mesaj.** H5'te yalnız izin verilen hata sınırını sağlayan biçimleri karşılaştır. Kaydedilen aktarım süresi kodlama, açma ve ek mesaj maliyetini aşmıyorsa FP32 kullan. Kısa satırda tek akış ve tek blokla başla. Büyük satırda blok bazlı down üretimi, TX ve GPU toplamasını örtüştür. Nihai residual için tüm benzersiz bloklar ve FIN gerekir. Blok sayısını azaltılmış toplama turu olarak raporlama.
4. **Kontrol trafiği.** D3 pencere onayını yalnız bağımsız dizilerde kullan. Tek dizide bir sonraki aktivasyona onay eklemeyi ancak bağımsız zaman aşımı, EOS, son token, iptal ve yinelenen mesaj yolu doğrulanırsa aç. Başarı ölçüsü daha az açıkta kalan bekleme ve aynı sıralı teslimdir.

### Uygulama sırası ve kabul

| Aşama | İş | Durum | Girdi | Kapanış koşulu |
| --- | --- | --- | --- | --- |
| P1-K1 | Asimetrik FFN ve katman başına paylaşım | Kısmi | B1–B3 | Blok sınırları ve iki bellek bütçesi korunur. Tam çoğaltılan katmanlar, beklenen tur sayısı ve tahmin hatası doğrulanır |
| P1-K2 | Erken RX, bağımsız TX ve GPU toplama (M4) | Kısmi | C2, C3, J11, M5 | RX önce veya sonra bittiğinde çıktı aynı kalır. Geciken TX toplamayı durdurmaz. Hatalı FIN ve iptal altında sızıntı olmaz |
| P1-K3 | Tensor TX sahipliği ve kopyasız çerçeveleme (M13) | Bekliyor | J8–J10, J13, M5 | Ara GPU kopyası, host paketleme kopyası ve yerel seçimde tam satır okuması sıfır. Dört dolu yuvada geri basınç doğrulanır |
| P1-K4 | Qualcomm QNN/Hexagon FFN adaptörü | Bekliyor | K1, J3 | Gerçek NPU üzerinde gate/up, SwiGLU ve down çalışır. SoC, çalışma zamanı, ağırlık dönüşümü, doğruluk ve gerçek operatör yerleşimi kaydedilir. Sessiz CPU geçişi kabul edilmez |
| P1-K5 | AHardwareBuffer ve olay devri | Bekliyor | K4, J8, J13 | Aynı tahsis GPU → NPU → GPU arasında yeniden kullanılır. Fence, eski nesil, uyumsuz düzen, iptal ve kapanış testleri geçer |
| P1-K6 | CPU/GPU/NPU yerleşimi | Bekliyor | K1, K2, K5 | Planlayıcı destek, bellek, geçiş süresi ve ölçülmüş maliyetle her rankta bir FFN yolu seçer. NPU yokken Vulkan veya CPU yolu yeniden üretilebilir |
| P1-K7 | İki Android cihazda kabul | Bekliyor | K2, K3, K6 | İki ayrı telefonun gerçek NPU sayaçları, rota, kopya dökümü, kalite ve tek dizi gecikmesi karşılaştırılır. PC hesaplamaya katılmaz |

**NPU adaptörü.** İlk prototipte yalnız FFN alt grafiği derlenir. Her telefonun hızlandırıcısını ayrı sorgula. QNN yolu ikinci cihazda desteklenmiyorsa uygun başka bir adaptör olmadan K7 çift NPU kabulünü kapatma. Q4_K ve Q6_K ağırlıkların doğrudan kullanılabildiğini varsayma. Gerekli dönüşümü yükleme sırasında yap, tepe bellek ve hata payına ekle. Derlenmiş grafiği model özeti, katman dilimi, şekil, tür, cihaz ve çalışma zamanı sürümüne göre ayır. CPU görevleri hazırlık ve kontrol kuyruğunda kalır. GPU, NPU, RX ve TX sınırlı kuyruklarla tamamlanma olaylarını DAG'a iletir. Çalışan istek sırasında hata olursa kısmen yazılmış KV'yi yayımlama. İlk sürümde yeni yerleşimi istek sınırında ve iki rankın kabulüyle etkinleştir.

**K7 doğrulama sırası.** Önce sentetik küçük modelde FP32 referansı, tam kapsam, tekil residual, eski epoch, sıra dışı tamamlanma ve bağlantı kesintisi testleri. Sonra aynı model, istem, bağlam ve üretim uzunluğunda her telefonu ayrı GPU ile, iki telefonu GPU+GPU ile, ardından her iki cihazda NPU etkin planla karşılaştır. Tek dizi TTFT, decode token/s, p50/p95, açıkta kalan iletişim, tur, uygulama ve hat baytları, kopya baytları, yuva beklemesi, NPU görevleri ve KV tepe belleğini ayrı kaydet. Kayıpsız yolda referans tokenları, dönüşümlü yolda önceden belirlenmiş hata ve token sapması sınırlarını denetle. En hızlı tek telefona karşı tekrarlanabilir kazanç ve kabul edilebilir p95 yoksa iki cihazı hız için varsayılan yapma. Toplam çoklu istek hızını ayrı değerlendir.

## 14. M — Düşük gecikmeli iletişim ve senkronizasyon

**Hedef** — Aynı model ve doğruluk düzeyinde, kesinleşen token başına kritik yolda kalan beklemeyi azalt. İlk referans iki ranklı FFN tensor paralelliğidir. Her etkin yol TCP/mTLS kullanır. USB paylaşımı bir IP bağlantısıdır. Yerel AHardwareBuffer kullanımı cihazlar arasında RDMA sağlandığını göstermez.

### İşler ve kabul sahipliği

**Kabul kaydı** sütunu hangi işin kapatılacağını gösterir. M1, M2, M5, M7 ve M8 bağımsız kayıtlardır. M1 tarihsel, M2 işlevsel ve M5, M7 ile M8 bekliyor. Diğer dokuz satırın ölçütleri ilgili ana kayda eklenir. Ana kayıt kısmen çalışıyor olsa bile yeni ölçüt için ayrıca kanıt gerekir.

| Madde | Geliştirme | Öncelik | Kabul kaydı | Girdi | Doğrulama |
| --- | --- | --- | --- | --- | --- |
| P1-M1 | Kalıcı QUIC akışları | Kapatıldı | Tarihsel | — | Yürütme yolu kaldırıldı. Eski ölçümler yalnız karşılaştırma içindir |
| P1-M2 | Kalıcı TCP_NODELAY ve karşılıklı TLS | P0 | İşlevsel | H1, A3 | TLS oturum çifti, iptal, eski nesil, kısmi mesaj ve rank kimliği testleri. Fiziksel hız kabulü açık |
| P1-M3 | Önceden ayrılmış TX/RX bellek bölgeleri | 🔴 P0 | J10 | J4, J9, C3 | Isınma sonrası sabit yükte yeni uygulama tamponu ayrılmaz. Dolu yuva ve iptalde nesil korunur |
| P1-M4 | Ayrı gönderim ve tamamlanma kuyrukları | 🔴 P0 | K2 | C2, C3, J11, M5 | TX kabulünden sonra ağ tamamlanması geciktirilir. Hazır toplama ilerler, TX verisi değişmez |
| P1-M5 | Kredi tabanlı akış kontrolü | 🔴 P0 | M5 | H1, J10, J13 | Taşma, çift kredi iadesi ve karşılıklı kilitlenme test edilir. İptal sonunda tüm krediler uzlaştırılır |
| P1-M6 | Token onayını sonraki çerçeveye ekleme | 🔴 P0 | D3 | D2, M7 | Uygun adımda ayrı ACK azalır. Son token, EOS, zaman aşımı ve kopmada tekil teslim korunur |
| P1-M7 | Onay beklerken geçici yürütme ve KV geri alma | 🔴 P0 | M7 | C1, E2, J13 | Hatalı onayda geçici KV, çıktı ve imleçler son kesin konuma döner. Sonraki token seri referansla eşleşir |
| P1-M8 | Doğrudan USB Bulk taşıma prototipi | 🟠 P1 | M8 | H1, M5, H6 | Uyumlu cihazda tethering olmadan doğrulanmış çift yönlü aktarım, kablo kopması ve güvenli yeniden açılış sınanır |
| P1-M9 | USB NCM ve alternatif bağlantı keşfi | 🟠 P1 | H6 | A3 | İki uçta etkin sürücü, arayüz, rota ve trafik doğrulanır. Destek yoksa gerekçe ve kullanılabilir yol kaydedilir |
| P1-M10 | Küçük mesajlarda maliyete duyarlı kodlama | 🔴 P0 | H5 | H1, G1, A3 | FP32, FP16, BF16 ve INT8 arasında hata sınırını sağlayan en düşük uçtan uca maliyetli biçim seçilir |
| P1-M11 | Küçük taslak model ve toplu doğrulama | 🔴 P0 | F4 | E1, E4, M7 | Kabul, kısmi ret ve ilk adayda ret sınanır. Taslak maliyeti dahil kesinleşen token/s ve tur/token raporlanır |
| P1-M12 | Yerel RDMA taşıma araştırması | 🟡 P2 | J16 | H1, J10, J13 | İki uçta uygun donanım varsa bellek kaydı ve gerçek aktarım doğrulanır. Aksi halde yetenek raporu ve TCP geri dönüşü sınanır |
| P1-M13 | Scatter/gather ve kopyasız çerçeveleme | 🟠 P1 | K3 | J8–J10, J13, M5 | Başlık ve değişmez yük dilimleri tek ara vektörde birleştirilmez. Kısmi yazım ve yeniden iletimde sahiplik korunur |
| P1-M14 | Taşıma maliyetine duyarlı plan seçimi | 🔴 P0 | B3 | B1, B2, A4, H1 | Tek cihaz, tam TP, FFN ve katman grubu adayları aynı profilde sıralanır. Tahmin hatası ve seçim gerekçesi kaydedilir |

### M1–M5 ve M13 · Veri yolu sözleşmesi

[MatrixLink](../../crates/transport/src/matrix.rs) kalıcı veri ve kontrol bağlantılarını kullanır. [Taşıma katmanı](../../crates/transport/src/tcp.rs) çift yönlü sıra numarasıyla uzunlukları doğrular. Eski M1 yoluna dönüş yoktur.

- **Çerçeve sınırı.** Kalıcı akışta FIN oturumu bitirir. Her mesajı sürüm, sınırlı uzunluk, plan özeti, epoch, dizi, konum, işlem, katman, blok ve biçimle doğrula. Son blok ve toplam boyut doğrulanmadan sonucu yayımlama. Kesik akışı iptal et. Eski eşlerle mevcut akış biçiminde kal.
- **Kredi ve sahiplik.** Her yön için başlangıç kredisi karşı tarafın ayırdığı boş RX yuvası ve bayt bütçesiyle sınırlıdır. Veri göndermeden önce kredi al. RX tüketicisi tamamlandığında aynı nesil için bir kez iade et. Yerel TX yuvasını son taşıma referansı bırakır. Kredi, ACK ve iptal için veri kuyruğundan bağımsız ilerleyebilen kontrol kapasitesi ayır.
- **Bağımlılık.** [Bugünkü FFN döngüsünde](../../crates/inference/examples/stage/dag.rs) erken RX vardır. K2 için yerel katkı, doğrulanmış RX ve garantili TX kabulü toplamayı başlatır. Sonraki TX hatası epoch’u geçersiz kılar. Bekleyen işleri ve tamponları güvenli kapat. K3’te önce tek yuva sahipliğini doğrula, ardından M13 ile çok parçalı aktarımı aynı kabul kaydında tamamla.

### M6, M7 ve M11 · Geçici hesap ile kesin teslim

Önce M7 ile tek konumluk geçici pencere kur. Onaylı KV imlecini sabit tut. Geçici sayfaları ve varsa örnekleme durumunu ayrı izle. Eşin önceki tokenı doğruladığı ilk uygun dönüş çerçevesi M6 onayını taşır. Sonraki verinin kendisi onaya bağlıysa bağımsız kontrol yolunu hemen kullan. Onay gelmeden dışarı token verme veya geçici KV’yi kalıcı sayma. Eski, kayıp ve yinelenen ACK, EOS, iptal ve son token için ayrı test yaz.

M11’de [mevcut tek adaylı yolu](../../crates/inference/examples/stage/main.rs) referans tut. Aynı tokenizer ile önce iki, sonra dört taslak tokenı tek dizide nedensel maske ve geçici KV ile doğrula. Bağımsız dizileri gruplayan E4 tek başına yeterli değildir. İlk uyuşmazlıkta yalnız doğrulanmış öneki tut, hedef model kararını uygula ve kalan sayfaları bırak. İlk kabul greedy modunda taslaksız sonuçla birebir eşleşme gerektirir. Her katmanda konumları birlikte göndermeden tur azalması varsayma.

### M8–M10, M12 ve M14 · Bağlantı ve seçim

H6’da önce aktif USB ağ modunu doğrula. M8 için Android Open Accessory ve PC tarafında asenkron USB Bulk desteğini ayrı araştır. NCM bir ağ arayüzüdür, doğrudan Bulk için önkoşul değildir. USB-C konektörü veya sürücü tanımlayıcısı M12 için yeterli kanıt sayılmaz. J16 kapsamında fiziksel RDMA testi yalnız uyumlu iki uçta açılır.

M10 kararında kodlama, kopya, hat ve çözme süresini birlikte kullan. Eşik aşılırsa FP32’ye dön. M14 bu profili yük boyutu, bağlantı, cihaz çifti ve yürütme evresine göre saklar. H8 bağlantı ve collective yöntemini, B3 modelin yerleşimini seçer. Hedef tek diziyse en hızlı uygun tek cihazı da karşılaştır. Fiziksel rota değişince eski tahminleri geçersiz kıl.

<a id="14-teslim-sırası-ve-kabul-kaydı"></a>

## 15. Teslim sırası ve kabul kaydı

**İlk karar** — Aynı derlemede darboğazın eşin geç hazır olması, yerel GPU, kopya veya ağ kaynaklı olup olmadığını ayır. İki taraf eşzamanlı gönderdiğinde her toplama bir tam RTT tutmayabilir. Aktarım beklemesini salt ağ süresi olarak kullanma.

| Sıra | İşler | İlerleme koşulu |
| --- | --- | --- |
| 1 · P0 | A2–A4, G1, B2 ve H1 | Tek cihaz ve iki rank referansını aynı sürümle kaydet. Aynı rotada 22 × 4 KiB ve 44 × 8 KiB karşılıklı değişimi hesaplamasız ve gecikme enjeksiyonlu ayır. GPU hazır, RX tamam, TX kabul, TX bitiş ve ACK olaylarını ilişkilendir |
| 2 · P0 | M3 → M5 → M4 ile K3 tek yuva yolu | Gecikmiş TX altında toplama ilerler. Kopya baytları, yuva beklemesi, geç olaylar ve iptal sonrası kaynak iadesi doğrulanır |
| 3 · P0 | M2, M10, M14 ve K1 | Eski sürümün karşılaştırılabilir kayıtları varsa aynı yükte değerlendir. Aksi halde hızlanma doğrulanmamış kalır |
| 4 · P0 | M7 → M6 ve M11 | Önce geri alma güvenliğini kanıtla. Onay birleştirme ve taslak modeli ayrı değerlendir. Kabul edilen token başına tur, bayt, gecikme ve ek KV belleğini raporla |
| 5 · P1 | M9 → M8, M13, H8 ve B4 | Uyumlu bağlantı ve cihazları karşılaştır. M9’da NCM bulunmaması M8’i engellemez. Ayrı yük dilimlerinde K3 kabulünü kapat |
| 6 · P1 | E6 → E5, J17 ve K4 → K5 → K6 → K7 | Sıcak istem, model yükleme ve iki telefonda NPU etkisini ayrı doğrula. K7 kapanmadan NPU varsayılan olmasın |
| 7 · P2 | B5 → B6 ve M12 | MoE doğruluğu ve RDMA donanım uygunluğu ayrı değerlendirilir |

C4’ün geniş performans karşılaştırması ertelendi. F1–F3 donduruldu. F4’ten yalnız M11 kapsamı açıldı. Aşağıdaki eski sıralama önceki kararları izlemek için korunur.

**P2 sonrası kayıt**

**Uygulandı** — Karışık Q4_K/Q6_K projeksiyonları tek ve çok satırlı kalıcı zincire bağlandı. [Sayısal test](../../backends/vulkan/src/attention.rs) tek ve dört satırdaki GQA sonuçlarını üç konum boyunca eşdeğer birleşik ağırlıklarla karşılaştırır. [Entegrasyon testi](../../tests/test_native_model.py) tek ve iki rankta token eşleşmesini, DAG kapsamını, KV iadesini ve pipeline gönderim sahipliğini denetler.

1. Bağımsız RX, GPU ve TX pencereleri uygulandı. C4 performans kabulü açık. Gönderimin bekletildiği bağımlılık testi ve tek pencereyle çıktı karşılaştırması işlevsel kanıttır.
2. Her rankta zincirin seçilmeme nedenini, yuva bekleme süresini ve kopyalanan baytları kaydet. İzleme yürütme yolunu değiştirmemeli.
3. Büyük sözlükte toplu çıktı projeksiyonunu küçük gruplara bölmeyi değerlendir. J11 performans karşılaştırması ve J16 açık.

Aşağıdaki tablo tarihsel bağımlılık sırasını gösterir. K7 için A2 karşılaştırmasında tabletin yerini ikinci Android telefon alır.

| Sıra | Çalışma | Sonraki kararı belirleyen kanıt |
| --- | --- | --- |
| 1 | A1, I1 ve A2 ile iki ayrı telefon ve dağıtık referans | İkinci cihaz aynı istek için hız mı, kapasite mi sağlıyor? |
| 2 | G1, A3 ve A4 ile GPU, CPU, aktarım ve kritik yol | En pahalı üç bağımlılık ve ölçüm belirsizliği |
| 3 | J2 → J3 → J14 → J1 ile Android bütçesi. A3 ve G1 sonrası J9 | Sabit sınırı kaldırmadan önce bellek baskısı ve üst sınır testleri |
| 4 | J4–J5 ve C1–C3 ile ortak tahsis, tutamaç ve görev altyapısı | Sahiplik, hizalama ve güvenli iade |
| 5 | G2–G7, G10, J6, J13, J7–J8 ve J12 ile GPU yolu | Host okuma sayısı, KV sahipliği ve bloklayan bekleme |
| 6 | H1–H2, J10–J11, H5–H7 ile ağ ve GPU toplama deneyleri | Kopya sayısı, gerçek rota ve açıkta kalan iletişim süresi |
| 7 | I2–I4, B1–B3, H8, kernel fusion ve kuantize matris deneyleri | Attention ve FFN için bağımsız maliyet tabloları |
| 8 | B4, C4, E1 ve E4 ile asenkron yürütme ve çoklu istek | Kısa isteğin erken teslimi, gerçek GPU gruplaması ve toplam hız |
| 9 | C5, D1–D3, E2–E3, G8–G9, H3–H4, J15–J16 | Kritik yola göre parçalı toplama, seçim, bellek ve iletişim deneyleri |
| 10 | F1–F3, I5–I7 ve F4 | Isı, topoloji, aşama geçişi ve doğrulanmış taslak kazancı |

A3 sonrasında bağlantı testleri diğer çalışmalarla paralel ilerleyebilir. C1–C3 temelini erken kurmak G serisinde ayrı bir görev ve tampon altyapısı geliştirme ihtiyacını azaltır. Her değişkeni önce tek başına, sonra kazanç sağlayan birleşimleri birlikte ölç.

### Her deneyde aynı ölçüm kuralları

- TTFT'yi istemcide kabulden ilk onaylı tokena kadar ölç. Kuyruk ve cihaz içi süreleri ayır. Decode hızı en az iki çıktı için `(N − 1) / (son token zamanı − ilk token zamanı)`.
- Toplam hız için tüm doğrulanmış çıktıları ortak duvar süresine böl. Cihaz sürelerini toplama. Koşu başına p50/p95/p99, tekrarlar arası dağılım ve örnek sayısını ver. 99 aralıkta p99 uç örneğe dayanır. Kuyruk davranışı için uzun seri topla.
- Giriş ve çıktı kimlikleri, EOS, KV konumu ve ilk sapmadaki logits farkını kontrol et. Hata enjeksiyonundan sonra rezervasyonlar başlangıç düzeyine dönmeli. İlk hata kaydı korunmalı.
- Adayı varsayılan yapmadan önce kabul edilebilir gecikme, bellek ve hata sınırlarını deney kaydına yaz. Kazanç ölçüm oynaklığından ayırt edilemiyorsa referans yolu koru. Olumsuz deney de karar kanıtıdır.
- Ham fiziksel cihaz izleri, özel kimlikler ve davetler Git dışında tutulur. Depoda yeniden üretim adımları, ölçütler ve [teknik karar](../adr/README.md) bulunur.

### Deney kayıt şablonu

```text
Aşama / hipotez / değiştirilen tek parametre
Sürüm / model özeti / backend / ağ ve termal koşullar
Referans ve aday plan / rank başına bellek ve görev bütçesi
Başarı eşiği / tekrarlı ölçüm / örnek sayısı / izleme ek maliyeti
TTFT / decode token/s / toplam token/s / p50 / p95 / p99
Kritik yol / GPU / açıkta kalan iletişim / ACK / kopya baytları
Doğruluk / iptal ve hata testleri / kalan rezervasyonlar
Karar / geri dönüş yolu / sonraki deney
```

<a id="15-tasarım-kaynakları-ve-theta-deneyleri"></a>

## 16. Tasarım kaynakları ve Theta deneyleri

- [Apple MLX ve RDMA araştırması](https://machinelearning.apple.com/research/mlx-distributed-inference) — CPU–GPU senkronizasyonu, farklı bağlamlarda pipeline ve tensor karşılaştırması, parçalı prefill. G7, I2 ve I3 için deney tasarımı.
- [WWDC26 dağıtık MLX sunumu](https://developer.apple.com/videos/play/wwdc2026/233/) — JACCL ile collective katmanının ayrılması, bağlantı topolojisi ve RDMA. H1, H2 ve H8 için mimari referans.
- [MLX](https://github.com/ml-explore/mlx) ve [MLX-LM](https://github.com/ml-explore/mlx-lm) — Ortak bellekte veri ömrü ve model bölme yaklaşımı. G2 ve B1 için kaynak kod incelemesi.
- [EXO ana projesi](https://github.com/exo-explore/exo) — İncelenen fork ve tasarım kararları aşağıda ayrı kaydedildi.
- [Heterojen Mac Studio ölçümü](https://echalupa.com/blog/exo-heterogeneous-mac-studio-cluster) — Aynı cihazlarda farklı iletişim yöntemlerini ve prefill ile decode sonuçlarını ayrı ölçme fikri. Tek kullanıcı deneyini Android için hız hedefi olarak kullanma.
- [Android MemoryInfo](https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo) ve [Vulkan bellek bütçesi](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html) — J2 ve J14 için sistem baskısı ve GPU tahsis sınırları.
- [Android AHardwareBuffer](https://developer.android.com/ndk/reference/group/a-hardware-buffer) ve [Vulkan Android dış belleği](https://docs.vulkan.org/refpages/latest/refpages/source/VK_ANDROID_external_memory_android_hardware_buffer.html) — J6–J8 için paylaşım, biçim ve sahiplik koşulları.

Bu kaynaklar mimari referanstır. Theta kendi GGUF motorunu korur. Apple donanımında ölçülen hızlar Android veya Wi-Fi için kabul eşiği oluşturmaz.

### EXO incelemesi

Referans [techsd/exo-AI-cluster, 9b5cae3](https://github.com/techsd/exo-AI-cluster/tree/9b5cae3db67418f6914897b54d1db0a9d9b713b6) sürümüdür. Theta kendi GGUF, Vulkan ve TCP/mTLS yollarını korur. Apple Silicon ve Thunderbolt sonuçları Android performans hedeflerine aktarılmaz.

| İncelenen uygulama | Theta kararı |
| --- | --- |
| [Yerleşim](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/master/placement.py) ve [topoloji](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/shared/topology.py) | B4 ve H8 bağlantı grafiğini kullanır. Bellek uygunluğundan sonra operatör ve ağ maliyetleriyle seçim yapılır. |
| [Model stratejileri ve bağımlılıklar](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/worker/engines/mlx/auto_parallel.py) | B5 ve B6 mimariye göre bölünmeyi tanımlar. K2 bağımlılıkları DAG olaylarına taşır. Llama için tam TP ve yerel attention seçenekleri ayrı kalır. |
| [Ring ve JACCL seçimi](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/worker/engines/mlx/utils_mlx.py) | H1 ve J16 algoritma ile fiziksel taşıma seçimini ayırır. |
| [KV önbelleği](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/worker/engines/mlx/cache.py) ve [üretim](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/worker/engines/mlx/generator/generate.py) | E5 en uzun ortak başlangıcı arar. E6 ortak sayfaları referansla paylaşır. |
| [Dilim indiricisi](https://github.com/techsd/exo-AI-cluster/blob/9b5cae3db67418f6914897b54d1db0a9d9b713b6/src/exo/download/impl_shard_downloader.py) | J17 doğrulanmış ağırlık dilimlerini cihazda tekrar kullanır. |
