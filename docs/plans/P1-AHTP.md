# P1 — Asynchronous Heterogeneous Runtime

[Genel P1 planı](P1.md) · [P0-C çıkarım motoru](P0-C.md) · [Çalıştırma kılavuzu](../quick-start.md) · [Karar kayıtları](../adr/README.md)

**Durum** — Vulkan için DAG üzerinde karışık kuantizasyonlu kalıcı aktivasyon zinciri, dört yuvalı paylaşım ve Android donanım tamponları koşullu olarak kullanılabiliyor. Bu belgede sıfır kopya için kullanılan P0–P2 adları geliştirme adımlarını belirtir. Yol haritasındaki renkler önceliği gösterir. İşlevsel doğrulama ile [performans kabulü](../quick-start.md#ahtp-ölçümleri) ayrı izlenir.

**Fiziksel doğrulama** — [USB-C üzerinden iki GPU](#usb-c-ile-iki-gpu) ile H5 adaptif aktarım, H6 kablolu rota ve J11 GPU toplaması birlikte çalıştı. TinyLlama için yerel attention, konum başına karşılıklı toplama sayısını 44'ten 22'ye düşürdü. Token seçimi ve onay trafiği ayrıca sürüyor.

**Yerleşim kararı** — Tek cihaza sığan TinyLlama için tek telefon ve tek PC GPU sonuçlarını ayrı referanslar olarak tut. İkinci cihazı aynı isteğe eklemek için aynı modelde token aralığının kısaldığını doğrula. Bağımsız isteklerde toplam hızı ve büyük modellerde kapasiteyi ayrı değerlendir.

| Kullanım | İyileştirilecek ölçü | Korunacak sınır |
| --- | --- | --- |
| Etkileşimli CLI | İlk token süresi (TTFT), p50 ve p95 token aralığı | Doğruluk, p99, cihaz belleği |
| Eşzamanlı API istekleri | Ortak zaman aralığında toplam token/s | Kısa isteklerin bitiş süresi ve en uzun kuyruk beklemesi |
| Büyük model | Çalıştırılabilen model ve bağlam boyutu | Bellek bütçesi, kararlılık, kabul edilebilir gecikme |
| Uzun oturum | Isınma sonrasındaki sürekli üretim hızı | Termal sınırlar, ölçülebiliyorsa joule/token |

**Kapsam** — A–F gruplarındaki 24 çalışma, G grubunda 10 GPU, H grubunda 8 iletişim, I grubunda 7 prefill/decode ve J grubunda 16 bellek yönetimi çalışmasıyla genişletildi. G1 ve I1, A1 sonrasında, H6 ise A3 sonrasında başlayabilir. Deney sonuçları uygulama sırasını belirler.

## 1. Yol haritası

🔴 İlk uygulama önceliği · 🟠 Ölçüm ve altyapı hazır olduğunda · 🟡 Temel yol kararlı olduğunda

Bağımlılıklar ilk doğrulama için gereken çıktıları gösterir. Harf sırası takvim sırası değildir. Örneğin E1 için D serisinin bitmesi gerekmez.

| Aşama | Geliştirme | Öncelik | Girdi | Tamamlanma kanıtı |
| --- | --- | --- | --- | --- |
| P1-A1 | Operatör seviyesinde profiling | 🔴 | Mevcut motor | Tek tokenın CPU, GPU ve ağ olayları eşleştirilir. İzleme ek maliyeti ölçülür |
| P1-A2 | Tek telefon ve tek tablet benchmarkları | 🔴 | A1 | Aynı model ve istemde tek cihazlar, pipeline ve iki tensor planı karşılaştırılır |
| P1-A3 | Ağ ve senkronizasyon mikro benchmarkları | 🔴 | A1 | Hesaplamasız aktarım ve gecikme enjeksiyonu eş beklemesini ayırır |
| P1-A4 | Kritik yol analizi | 🔴 | A2, A3 | Yavaş tokenı belirleyen bağımlılık, rank, katman ve açıklanamayan süre bulunur |
| P1-B1 | Attention ve FFN bağımsız sharding | 🔴 | A2 | Farklı paylarda matris kapsamı, KV sahipliği ve çıktı eşleşmesi doğrulanır |
| P1-B2 | Donanım performans kalibrasyonu | 🔴 | A1, A3 | Operatör, dilim genişliği, bağlam ve batch için maliyet tablosu çıkarılır |
| P1-B3 | Otomatik partition optimizer | 🔴 | A4, B1, B2 | Seçilen planın tahmin hatası ve ölçülen en iyi plana göre kaybı raporlanır |
| P1-B4 | Dinamik worker grup seçimi | 🔴 | B3 | Yavaş veya belleği yetersiz cihazın dışarıda bırakıldığı test edilir |
| P1-C1 | DAG tabanlı execution engine | 🔴 | A4 | Rastgele tamamlanma sırasında bağımlılıklar ve referans çıktılar korunur |
| P1-C2 | Asenkron compute ve network kuyrukları | 🔴 | C1 | A beklerken hazır B ilerler. Kuyruk büyümesi sınırlıdır |
| P1-C3 | GPU buffer pooling ve double buffering | 🔴 | A1, C1 | Uçuşta 1/2/4 işte erken tampon kullanımı ve sızıntı bulunmaz |
| P1-C4 | Communication-computation overlap | 🔴 | C2, C3 | Aynı iş yükünde örtüşen süre ve uçtan uca kazanç ayrı ölçülür |
| P1-C5 | Incremental reduction | 🟠 | C4 | Parçalı ve tam toplama için hata, mesaj sayısı ve p95 karşılaştırılır |
| P1-D1 | Distributed vocabulary projection | 🟠 | B1, C1 | Yerel adaylardan global greedy kimliği ve eşit skor kararı doğrulanır |
| P1-D2 | Control Plane token selection | 🟠 | D1, A3 | PC ve grup koordinatörü aynı adaylarla aynı tokenı seçer. Ek tur maliyeti ölçülür |
| P1-D3 | Asenkron token acknowledgment | 🟠 | C2, D2 | Geç, yinelenen veya kayıp ACK altında tekil ve sıralı teslim korunur |
| P1-E1 | Continuous batching | 🔴 | C1, C2 | Kısa B biter, uzun A sürerken kapasitesi C'ye geçer |
| P1-E2 | Paged KV cache | 🟠 | E1, C3 | Sayfa sahipliği, parçalanma ve iptal sonrası boş sayfa sayısı doğrulanır |
| P1-E3 | Chunked prefill | 🟠 | E1 | Uzun istem sırasında kısa isteğin TTFT ve decode p95 değerleri ölçülür |
| P1-E4 | Gerçek GPU batched execution | 🟠 | E1, C3 | GPU izinde aynı çağrıda birden çok dizi işlenir. Tekil sonuçlarla eşleşir |
| P1-F1 | Termal adaptasyon | 🟠 | B2, B4 | Isınma boyunca plan geçiş maliyeti ve kalıcı hız izlenir |
| P1-F2 | Çoklu hesaplama grupları | 🟠 | B4, E1 | Gruplar bağımsız ilerler. Bir grup arızası diğerinin KV durumunu etkilemez |
| P1-F3 | Otomatik topoloji seçimi | 🟠 | A3, B4, F2 | Gecikme, kapasite ve toplam hız hedefleri için seçim gerekçeleri yeniden üretilebilir |
| P1-F4 | Gelişmiş speculative decoding | 🟡 | C4, E1, E4 | Taslak kabulü, geri alma maliyeti ve doğrulanmış token/s birlikte raporlanır |
| P1-G1 | CPU–GPU aktarım profili | 🔴 | A1 | Token ve operatör başına okuma, yazma, kopya baytı ve CPU beklemesi izde ayrılır |
| P1-G2 | GPU'da kalıcı ara aktivasyonlar | 🔴 | G1, C3, J5 | Ardışık iki uyumlu operatör arasında host okuması kalmaz. Tepe bellek ve çıktı doğrulanır |
| P1-G3 | GPU'da KV cache | 🔴 | G2 | KV geçmişi her adımda CPU'ya dönmez. Dizi iptalinde alan güvenle geri alınır |
| P1-G4 | GPU RoPE kernel'i | 🔴 | G2 | Farklı konumlarda ve GQA dilimlerinde döndürülmüş Q/K referansla eşleşir |
| P1-G5 | GPU attention ve softmax | 🔴 | G3, G4 | Causal mask, GQA ve uzun bağlam sonuçları doğrulanır. Ara skorlar hosta dönmez |
| P1-G6 | GPU RMSNorm ve residual fusion | 🔴 | G2, G5 | Residual bir kez eklenir. Ayrı ve birleşik sürümlerde hata, süre ve ara yazımlar ölçülür |
| P1-G7 | Asenkron GPU tamamlanma bildirimleri | 🔴 | G1, C2, C3 | GPU sonucu beklenirken hazır iş ve ağ olayları ilerler. İptal sonrası geç olaylar güvenle atılır |
| P1-G8 | GPU üzerinde token argmax | 🟠 | G2 | Tam logits yerine kimlik ve gerekirse skor okunur. Eşitlik ve EOS davranışı korunur |
| P1-G9 | Bloklu attention ve çevrimiçi softmax | 🟠 | G5, I2 | Tam skor matrisini saklamadan uzun bağlamda bellek, hata ve TTFT karşılaştırılır |
| P1-G10 | GPU komut kaynaklarının yeniden kullanımı | 🔴 | G7 | Komut kayıt süresi, descriptor tahsisi, submit sayısı ve p95 karşılaştırılır |
| P1-H1 | Bağımsız collective iletişim arayüzü | 🔴 | A3 | Aynı toplama sözleşmesi loopback ve QUIC ile doğrulanır. Mevcut iki rank yolu korunur |
| P1-H2 | Direct, Ring ve Tree karşılaştırması | 🔴 | H1 | Aynı yükte gecikme, trafik ve yavaş eş etkisi çıkarılır. Fiziksel ve benzetim sonuçları ayrılır |
| P1-H3 | Recursive doubling | 🟠 | H2 | İkinin kuvveti olan gruplarda doğru sonuç, diğerlerinde doğrulanmış alternatif yol gösterilir |
| P1-H4 | ReduceScatter ve AllGather | 🟠 | H1 | Düzensiz dilimler ve son kısmi blokta birleşik sonuç All-Reduce referansıyla karşılaştırılır |
| P1-H5 | Adaptif aktivasyon aktarımı | 🔴 | H1, G1 | FP32 referansına göre ağ baytı, dönüştürme süresi, sayısal hata ve token sapması raporlanır |
| P1-H6 | USB üzerinden ağ benchmarkı | 🔴 | A3 | Gerçek veri rotası doğrulanarak USB ağ paylaşımı ve Wi-Fi karşılaştırılır |
| P1-H7 | Ethernet worker benchmarkı | 🔴 | A3 | Adaptör, bağlantı hızı ve rota kayıtlarıyla kablolu gecikme ve üretim hızı ölçülür |
| P1-H8 | Topolojiye göre collective seçimi | 🔴 | H2, B2 | Mesaj boyutu ve bağlantı profiline göre seçim, elle ölçülen en iyi yöntemle karşılaştırılır |
| P1-I1 | Ayrı prefill ve decode profilleri | 🔴 | A1 | Kuyruk, ilk ileri geçişler, ilk seçim ve sonraki token aralıkları ayrı raporlanır |
| P1-I2 | Bağlam uzunluğu benchmark matrisi | 🔴 | I1, A2 | Desteklenen her uzunlukta tüketilen giriş, çıktı sayısı, TTFT, token/s ve KV tepe belleği kaydedilir |
| P1-I3 | Prefill için GEMM optimizasyonu | 🔴 | I2, G2 | Aynı istemde sıralı matris-vektör çağrıları ve çok satırlı kernel karşılaştırılır |
| P1-I4 | Decode için GEMV optimizasyonu | 🔴 | I2, B2 | Gerçek kuantize dilimlerde satır süresi, etkin bant genişliği ve token aralığı ölçülür |
| P1-I5 | Aşamaya göre plan seçimi | 🟠 | I3, I4, B3 | Tek plan ve çift plan, geçiş maliyeti dahil farklı giriş ve çıktı uzunluklarında karşılaştırılır |
| P1-I6 | KV cache taşıma | 🟠 | I5, G3, E2 | Kesilen aktarımda eski sahip korunur. Başarılı geçişte konum ve sonraki token referansla eşleşir |
| P1-I7 | Prefill ve decode için ayrı gruplar | 🟡 | I6, F2 | Taşıma, kuyruk ve ortak ağ yükü dahil toplam hız ve istek gecikmesi tek grupla kıyaslanır |
| P1-J1 | Sabit 512 MiB sınırının kaldırılması | 🔴 | J2, J3, J14 | Yeterli kapasitede 512 MiB üstü oturum açılır. Aşırı talep tahsisten önce gerekçeli reddedilir |
| P1-J2 | Dinamik Android bellek bütçesi | 🔴 | G1 | Otomatik ve manuel kiplerde etkin sınır, güvenlik payı ve kısıtlayan kaynak görünür |
| P1-J3 | Model ve aktarım bütçelerinin ayrılması | 🔴 | J2 | Model, KV, çalışma alanı ve ağ rezervasyonları tek toplam tavanı aşamaz |
| P1-J4 | Ortak bellek tahsis yöneticisi | 🔴 | J3 | Hizalama, alt tahsis, sahiplik ve eşzamanlı rezervasyon testleri geçer |
| P1-J5 | TensorHandle mimarisi | 🔴 | J4 | Operatörler tampon tutamacı devreder. Eski nesil, taşan aralık ve erken erişim reddedilir |
| P1-J6 | Kalıcı eşlenmiş tamponlar | 🔴 | J5, C3 | Destekli yolda her adımda yeniden eşleme gerekmez. Alternatif yol aynı sonucu üretir |
| P1-J7 | CPU–GPU paylaşımlı bellek | 🔴 | J6, J13 | Paylaşımlı ve kopyalı yolların doğruluğu, kopya baytı ve p95 gecikmesi karşılaştırılır |
| P1-J8 | AHardwareBuffer entegrasyonu | 🔴 | J7 | Destekli cihazda Vulkan içe aktarımı, tutarlılık ve kapanış doğrulanır. Diğerlerinde geri dönüş sınanır |
| P1-J9 | Ağ serileştirme kopyalarının kaldırılması | 🔴 | A3, G1 | Uyumlu little-endian yolda ara paketleme kalkar. Mevcut tel biçimi ve doğrulamalar korunur |
| P1-J10 | Kalıcı ağ TX/RX tampon havuzu | 🔴 | J4, J9, C3 | Sabit boyut ve eşzamanlılıkta ısınma sonrası mesaj başına yeni uygulama tamponu ayrılmaz |
| P1-J11 | GPU üzerinde doğrudan reduction | 🔴 | J7, J10, G6, H1 | GPU toplaması CPU referansıyla eşleşir. Eksik veya yinelenen katkı residual'ı bozmaz |
| P1-J12 | Native Vulkan performans prototipi | 🟠 | G1, J5 | wgpu ve ash ile aynı matvec ve tampon deneyinin süre, kopya ve bellek farkı raporlanır |
| P1-J13 | Asenkron bellek senkronizasyonu | 🔴 | G7, J5 | GPU, CPU ve ağ tamamlanmadan yuva yeniden kullanılmaz. İptal ve geç bildirimler sınanır |
| P1-J14 | Bellek baskısı ve OOM yönetimi | 🔴 | J3 | Baskı altında yeni iş kabulü sınırlanır. Tahsis hatasında kısmi rezervasyonlar geri alınır |
| P1-J15 | Bellek parçalanması profili | 🟠 | J4, E2 | Değişken istek yükünde ayrılmış, kullanılan, boş ve en büyük bitişik alan zaman serisi çıkarılır |
| P1-J16 | RDMA uyumlu taşıma araştırması | 🟡 | H1, J10, J13 | Uyumlu donanımda kayıt ve aktarım maliyeti ölçülür. Destek yoksa yetenek raporu ve QUIC geri dönüş testi sunulur |

## 2. Mevcut motor ve hedef mimari

[Planlayıcı](../../theta_model/plan.py) katmanları veya bir katmanın işini ranklar arasında böler. Rank, hesaplama grubundaki bir süreçtir. [Stage döngüsünde](../../crates/inference/examples/stage/main.rs) iki ranklı tensor planı her katmanda FFN katkılarını, attention bölündüğünde ayrıca attention katkılarını değiştirir. Pipeline bölüm sınırlarında aktivasyon gönderir. Son bölüm sonucu seçim için rank 0'a döner.

### Sıfır kopya desteği

| Aşama | Etkin olduğunda | Kalan sınır |
| --- | --- | --- |
| P0 · [Vulkan aktivasyonları](../../backends/vulkan/src/activation.rs) | Tek rank veya saf pipeline içinde yerel katmanlar boyunca aktivasyon, RMSNorm, attention, KV, residual ve FFN GPU'da kalır | Rankın tüm katmanları uyumlu olmalı. Tensor ve hibrit yürütme bu zinciri kullanmaz |
| P1 · [Paylaşımlı havuz](../../backends/vulkan/src/ring.rs) | Giriş embedding'i veya gelen FP32 satır doğrudan eşlenmiş yuvaya yazılabilir. Dört yuva, yuva başına en çok dört bağımsız satır | Standart eşlemede GPU kullanımı öncesi eşleme bırakılır ve sonuç tekrar eşlenir. Desteksiz cihazda kopyalı yol kalır |
| P2 · [Android](../../backends/vulkan/src/android.rs) ve [Quinn](../../crates/transport/src/matrix.rs) | Uyumlu Android cihazda kalıcı eşlenmiş AHardwareBuffer. Little-endian göndericide Quinn çıkış yuvasının sahipliğini devralabilir | İki özellik bağımsızdır. QUIC, işletim sistemi ve ağ donanımı içinde kopyasız aktarım garantisi yok. RDMA uygulanmadı |

**Etkinleşme koşulları** — [Yükleyici](../../crates/inference/examples/stage/math.rs) her yerel katmanda birleşik `attn_qkv` veya ayrı `attn_q`, `attn_k`, `attn_v` arar. Ayrıca `attn_output`, `ffn_swiglu` ve `ffn_down` için birer paketli ağırlık yuvası ve yoğun RMS ağırlıkları arar. [Vulkan](../../backends/vulkan/src/lib.rs) 64 veya 128 elemanlı attention başlıkları, 1–2048 konumluk bağlam, KV bağlama sınırı ve çalışma alanını denetler. Dahili toplu işlem kapasitesi en az iki olmalıdır. Tek satırlık istek de uygun olabilir. Çok satırlı pencere bağımsız ve uyumlu diziler gerektirir. Aynı dizinin ardışık konumları bu şekilde paralelleşmez. `--trace-position` seçiliyse kalıcı zincir atlanır.

**Karışık QKV desteği** — `fused_groups` aynı türdeki matrisleri birleştirmeye devam eder. [Vulkan attention](../../backends/vulkan/src/attention.rs) farklı türlerde her matrisi kendi paketli biçiminde okur. Q ve K için Q4_K, V için Q6_K kullanılabilir. Üç ayrı projeksiyon aynı komut tamponuna kaydedilir. Her dizinin GPU çalışma alanındaki satır adımı Q, K ve V genişliklerinin toplamıdır. Katmanlar arasında CPU dönüşü veya yeniden kuantizasyon gerekmez. Her matris tek yuvaya sığmalıdır. İncelenen TinyLlama örneğinin 12 birleşik ve 10 ayrı QKV katmanı aynı zincire girebilir.

**Veri miktarı** — D = 2048 için bir FP32 satır 8 KiB. İki rank pipeline bir konum için gidiş ve dönüşte toplam 16 KiB taşır. 22 katmanlı iki rank tensor planında konum başına teorik yük aşağıdaki gibidir. İki yön dahildir. Başlıklar, token uzlaşması ve QUIC ek yükü hariçtir.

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
    A <-->|QUIC · kısmi aktivasyonlar| B
    A -->|Yerel aday| T
    B -->|Yerel aday| T
    T -->|Seçilen kimlik| A
    T -->|Seçilen kimlik| B
```

- **Control Plane** grubu, ağırlık yerleşimini, bağımlılık şablonunu, sahiplikleri ve bellek bütçesini belirler. Planı önceden dağıtır. Her GPU çağrısı için PC'ye gidip gelmek gerekmez. Web arayüzü worker yönetimi ve gözlem içindir.
- **Worker** yerel hazır iş kuyruğunu, ağırlıkları, özel KV cache'i, GPU komutlarını ve aktarım tamponlarını yönetir. Hazır sonuçları doğrudan tüketiciye yollar. PC model katmanı çalıştırmadan aday karşılaştırması yapabilir.
- **Veri yolu** doğrudan worker iletişimini referans alır. Merkezi toplama tasarımı aynı iş yükünde alternatif olarak ölçülür. İlgili işlemin bütün girdileri gelince yalnızca o işlemin bağımlıları serbest bırakılır.
- **Teknoloji** Theta'nın kendi GGUF motoru, Rust çalışma zamanı, mevcut QUIC/mTLS ve CPU, Vulkan, CUDA yolları korunur. Android NPU için operatör desteği ve kopya maliyeti ölçülen ayrı adaptör tasarlanır. Desteklenmeyen işlem için açık geri dönüş yolu gerekir.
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

### Referans deney

TinyLlama 1.1B Chat Q4_K_M, aynı dosya özeti, `Once upon a time`, greedy, bağlam 128, pencere 1, en çok 100 çıktı. PC yalnızca koordinatör. Ağırlık yükleme, prefill, decode, API kuyruğu ve kapanış ayrı zamanlanır. Tek cihazda bütçe yetmiyorsa güvenli bütçeyi yeniden belirle ve farkı kaydet. Sığmayan koşulu hız kıyasına katma.

1. Telefon tek başına, tablet tek başına, pipeline, TP 50/50 ve TP 75/25 koşularını sırayı değiştirerek çalıştır. Önce ısınma, sonra yapılandırma başına en az beş tekrar önerilir. Önceki tekil koşuları yalnızca başlangıç referansı say.
2. Cihaz başına monoton saat kullan. CPU kuyruğa giriş, hazır olma, submit, GPU başlangıç/bitiş, readback, gönderme, ilk/son bayt, toplama, seçme, ACK ve teslimi ilişkilendir. İzleri sabit kapasiteli tamponda tut. Düşen olayları ve izleme açık/kapalı farkını yaz.
3. QUIC üzerinde 104 B kontrol çerçevesi ile 1/4/8/16/32 KiB veri yüklerini dene. Sıcak bağlantıda çift yönlü aktarım, ping-pong ve 44 ardışık değişimi ölç. Bir eşe 1/3/5 ms yapay gecikme ekleyerek bekleme ayrımını doğrula.
4. Son tamamlanan bağımlılıktan geriye yürü. Bir GPU çağrısını hem host süresi hem GPU süresi olarak iki kez toplama. `forward_ns` içinde `gpu_dispatch_ns` bulunabilir. `transfer_wait_ns` eşin geç hazır olmasını da içerir. `token_sync_ns` ayrı raporlanır.

**Sayaç kontrolü** — Beş giriş ve EOS olmadan 100 çıktı için 104 konum işlenir. 22 katman × 2 toplama × 104 konum = **4.576 mantıksal All-Reduce**. Rank sayaçlarını toplama. 2.048 FP32 eleman, mesaj başına 8 KiB eder. İki rank için her birinin beklenen gönderimi 35,75 MiB, alımı da 35,75 MiB. Protokol ek yükü ve yeniden iletim ayrıdır.

**Merkezi alternatif** — Tüm kısmi vektörler PC'ye gidip toplam her worker'a dönerse konum başına yük yaklaşık `2 × N × 44 × 8 KiB` olur. İki worker için 1,375 MiB, on worker için 6,875 MiB. Bunlar teorik uygulama verisidir. Paylaşılan Wi-Fi üzerindeki gerçek maliyeti ve sunucunun kuyruk gecikmesini ayrıca ölç.

## 4. B — Donanıma göre yerleşim

**B1.** GQA grubunu koru. Dört KV başlığında 3/1 paylaşımı 24/8 sorgu başlığına karşılık gelir. FFN'de 5.632 kanalı 256 elemanlık 22 blok olarak ele al. Mevcut %75 planı 11 katmanda 16, diğer 11'inde 17 blok kullanır. Attention sabitken 17/5, 18/4, 19/3 ve 20/2 adaylarını bellek kontrolünden geçir. Gate ve up satırları ile down sütunları aynı aralığı kapsamalı. Farklı shard'lar arasında boşluk veya çift sahiplik olmamalı.

**B2.** Eşit büyüklükte iş için kapasiteyi yaklaşık ters servis süresinden, farklı dilimlerde iş miktarı / süre oranından başlat. Bu tahmini gerçek operatör ölçümüyle düzelt. Her backend için Q/K/V, attention, çıkış projeksiyonu, gate/up, down, logits ve kopyaları ayrı ölç. Prefill ve decode tablolarını ayır. Sabit dispatch maliyeti, ısı ve ağ etkileri yüzünden süreyi dilim genişliğiyle doğrusal kabul etme.

**B3.** Adayları önce bellek ve kuantizasyon hizalamasıyla ele. Bütçeye ağırlıkları, kopyalanan embedding ve normları, KV alanını, geçici aktivasyonları, ağ tamponlarını ve sürücü payını ekle. FP32 KV baytı yaklaşık `2 × 4 × yerel KV başlığı × başlık boyutu × yerel katman × ayrılmış konum` olur.

```text
katman süresi ≈ en geç biten attention + örtüşmeyen ilk aktarım
              + en geç biten FFN + örtüşmeyen ikinci aktarım
token süresi ≈ embedding + katman süreleri toplamı + çıktı başlığı + seçim ve onay
```

İletişim ölçümüne eş beklemesini ikinci kez ekleme. En iyi birkaç adayı cihazda dene. Seçilen adayın gerçek süresini en iyi ölçülen süreden çıkararak seçim kaybını kaydet.

**B4.** Hızlı uyarlamada mevcut ağırlıkların izin verdiği hazır işleri ve yeni istekleri yönlendir. Yavaş uyarlamada yeni planı hazırla, ağırlıkları doğrula ve tüm katılımcılardan kabul al. İlk sürümde istek sınırında geç. Aktif taşıma deneyi için KV sahipliği, geri dönüş ve sürüm uyuşmazlığı testleri zorunlu. Beklenen kalan süre kazancı taşıma maliyetini karşılamıyorsa yerleşimi koru.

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

**C5 uygulaması** — `--reduce-block` ile numaralı bloklar tek QUIC akışında alınır. Doğrulanan her blok özel projeksiyon vektörüne eklenir. Son boyut ve FIN doğrulaması başarılı olduğunda residual bir kez uygulanır. Eksik, yinelenen, sıra dışı ve kısa son bloklar için doğruluk testleri bulunur. Zaman karşılaştırması yapılmadı.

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

**D1–D3 uygulaması** — İki ranklı tensor planında `--vocab-shards rank0` ve `--vocab-shards pc` yerel greedy adaylarını birleştirir. Vulkan tek paketli dilimde kimlik ve skoru sekiz baytta okur. PC yanıtı bağımsız olarak doğrulanır. [Seçim kodu](../../crates/inference/examples/stage/selection.rs) ve token onayı plan, epoch, adım, dizi ve KV konumuna bağlıdır. Onay beklerken sıradaki bağımsız dizinin çıktı projeksiyonu çalışabilir. Onay süresi 30 saniyedir. Hatalı veya gecikmiş onay grubu durdurur. Kopma sonrası otomatik devam ve çerçeveye eklenmiş ACK uygulanmadı.

**D1.** Greedy için her dilim en yüksek skor ve global kimliği yollar. Eşitlikte küçük global kimliği seç. FP32 skor ve u32 kimlik, üst veri hariç rank başına 8 bayt eder. Yerel Top-K listelerinden global Top-K üretilebilir. Tam Top-P için eksik olasılık kütlesini yok sayma. İlk aşamada doğrulanmış tam logits yoluna dön.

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
- Dört yuvalı havuzda GPU tamamlanmasını, tüketici ömrünü ve Quinn'in son referansı bırakmasını ayrı izle. Yuva bekleme süresini GPU yürütme süresinden ayır.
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
             QUIC + mTLS → seçilmiş ağ arayüzü
```

**H1–H5.** Her çağrı grup, epoch, dizi, işlem, veri türü, şekil ve tampon sahipliğini taşısın. İşlem gönderilince scheduler bağımsız işi seçebilsin. Yalnızca sonucu tüketen görev tamamlanma olayını beklesin. Gecikmiş mesajı yeni isteğe bağlama. İptal ve hata davranışını aynı test paketiyle her algoritmada doğrula.

| Aday | İlk deney | Ölçülecek risk |
| --- | --- | --- |
| Doğrudan değişim | İki cihaz, 8 KiB | Gönderme ve eş beklemesi |
| Halka, ReduceScatter + AllGather | Artan mesaj boyutu ve grup sayısı | Fazladan ağ turları ve son kısmi dilim |
| Ağaç ve recursive doubling | Küçük mesaj ve çoklu eş | Yavaş dal ve eşleşme maliyeti |
| Merkezi toplama | PC üzerinden yıldız topolojisi | PC kuyrukları ve çift yönlü trafik |
| Hiyerarşik toplama | Hızlı alt gruplar ve yavaş gruplar arası bağlantı | Grup sınırı ve ortak Wi-Fi çekişmesi |

**H5 uygulaması** — [Kodlayıcı](../../crates/transport/src/activation.rs) varsayılan FP32 yolunu korur. `--activation auto` her blokta göreli L2 hatası en fazla %0,5 olacak şekilde ölçekli INT8, FP16 ve BF16 dener. Hiçbiri uygun değilse FP32 gönderir. Sabit sıkıştırma kipleri bu hata sınırını uygulamaz. [QUIC katmanı](../../crates/transport/src/matrix.rs) tür ve uzunluğu denetler. Tensor toplamında gönderen de kendi katkısını aynı baytlardan açar. `activation_tx` biçim başına blok sayısını, yükü ve FP32 karşılığını bildirir. Kayıplı aktarımın logit ve token sapması ile dönüştürme maliyeti için kabul ölçümü açık.

### H6–H8 · Bağlantı ve algoritmayı birlikte değerlendir

| Öncelik | Veri yolu | Doğrulama |
| --- | --- | --- |
| 🔴 | Mevcut Wi-Fi QUIC, USB tethering, USB-C Ethernet ve doğrudan kablolu Ethernet | Aynı QUIC/mTLS oturumu ayarları, model, dilim, MTU kaydı ve güç koşullarıyla A3 ve A2'yi tekrarla |
| 🟠 | Wi-Fi Direct, Wi-Fi 6E/7, Android USB bulk | Donanım ve sürücü desteğini kontrol et. USB bulk için ayrı çerçeveleme, kimlik doğrulama ve akış kontrolü maliyetini yaz |
| 🟡 | Uygun PC'lerde RDMA, Thunderbolt RDMA destekli Mac worker | Donanım varsa taşıma prototipi kur. Metal hesaplama adaptörünü ayrı deneyde değerlendir |

**H6 rota desteği** — `--usb-tether` Linux PC ve tek Android için [USB arayüzlerini ve iki yönlü rotayı](../../theta_model/usb.py) doğrular. QUIC uçlarını ilgili IPv4 adreslerine bağlar ve oturum açılışında karşı adresi kontrol eder. Paylaşımı veya sistem rotasını değiştirmez. USB trafiği fiziksel cihazlarla doğrulandı. Eş koşullarda Wi-Fi karşılaştırması açık.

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

H8, bağlantı başına RTT, bant genişliği, kayıp, p95, ortak kanal yükü, mesaj boyutu ve grup büyüklüğüne göre algoritma seçer. B4 cihazları, F3 modelin dağıtım biçimini seçer. Kararları aynı raporda ayrı alanlarda tut. Yeni yol ölçülemezse doğrulanmış QUIC yoluna dön.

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
- **J10** — Little-endian `send_owned` yolunda `Bytes::from_owner` yuvayı tutar. Quinn `write_chunk` ile aynı belleğin dilimlerini alır. Gönderim çağrısının bitmesi veya iptali tek başına yuvayı serbest bırakmaz. Yeniden iletim dahil son referansın bırakılması gerekir. Ödünç gönderim ve big-endian dönüştürme yolları korunur.
- **J11 uygulandı** — İki ranklı tensor planında [DAG](../../crates/inference/examples/stage/dag.rs) her uygun attention ve FFN projeksiyonunun GPU okuma tamponunu toplama için saklar. Toplu sonuçta her satır kendi ofsetini kullanır. [Vulkan](../../backends/vulkan/src/reduction.rs) karşı rankın katkısını dört yuvalı RX havuzunda alır. `receive_into()` kimlik, adım, blok sırası, uzunluk, sonlu değer ve akış sonunu doğruladıktan sonra [kernel](../../backends/vulkan/src/reduction.wgsl) aynı yuvaya `residual + (yerel + uzak)` yazar. Hatalı alımda GPU işi gönderilmez. DAG, sonuç tamamlanıp doğrulanınca bir sonraki düğümü serbest bırakır.

**Kalıcı tensor yolu** — Tek satırlı, izsiz, yerel attention kullanan Vulkan yürütmesinde [tensor adımı](../../backends/vulkan/src/activation/tensor.rs) residual ve yuvarlanmış yerel katkıyı ayrı yuvalarda tutar. [Shader](../../backends/vulkan/src/activation/tensor.wgsl) GPU üzerinde INT8, FP16, BF16 veya FP32 biçimini seçip ağ yükünü hazırlar. Gönderici aynı bitlerden yerel katkıyı oluşturur. Alıcı `receive_encoded` ile tek blokluk yükü doğrudan eşlenmiş yuvaya okur. Tür, uzunluk, sıra, sonluluk ve akış sonu doğrulanınca GPU sıkıştırılmış veriyi açar ve toplama ile sonraki RMSNorm'u aynı komut gönderiminde çalıştırır. Son katmandan sonra tam sonuç hosta döner. KV imleçleri başarılı tamamlanmadan ilerletilmez.

Bu yol 8–4096 elemanlı, dördün katı genişlikte uyumlu projeksiyonlar ister. Her katmanda ağ gönderimi için GPU okuma tamponuna aktarım ve Quinn için sahipli bayt kopyası sürer. `tensor_resident_layers` bu yoldaki satır-katman sayısıdır. `gpu_resident_readbacks` son aktivasyonu sayar, ağ katkılarının sayısını vermez. Çok satırlı tensor pencereleri genel projeksiyon yolunu kullanır. Katman grupları yerel P0 zincirini ve grup sınırında pipeline kodlayıcısını kullanır.

**Genel J11 yolunun sınırları** — Eşlenebilir Vulkan belleği, uygun satır hizalaması, yeterli bütçe ve GPU'da saklanabilen projeksiyon gerekir. `--reduce-block` parçalı CPU yolunu seçer. Konum izi, CPU backend'i ve desteklenmeyen projeksiyonlar CPU toplamasını kullanır. Yerel katkı ağ için hosta okunur, FP32 aktarımında GPU toplaması için yeniden yüklenmez. Sıkıştırılan katkı açıldıktan sonra GPU'ya tekrar yazılır. Residual GPU'ya yazılır ve toplam bir sonraki host işlemi için okunur. Bu yol P0'ın tüm katmanları kapsayan zincirinden bağımsızdır.

**J11 doğrulaması** — `gpu_reductions` tamamlanmış GPU toplamalarını, `gpu_ahb_reductions` bunların Android donanım tamponu kullanan alt kümesini sayar. Kapsamı rank başına `gpu_reductions / all_reduce` ile izle. Tam kapsamada her satır-katman çifti için yerel attention ile bir, bölünmüş attention ile iki toplama gerçekleşir. [Vulkan testi](../../backends/vulkan/src/attention.rs) ters sıradaki satırları FP32 referansıyla karşılaştırır ve eski tahsisleri reddeder. [Taşıma testleri](../../crates/transport/src/matrix.rs) eksik, geç ve yinelenen katkıları denetler. Performans karşılaştırması açık.

**Yolu doğrulama** — [Entegrasyon testlerinde](../../tests/test_native_model.py) `gpu_shared_slots` dört yuvanın pencere dağılımını, `gpu_ahb_windows` Android donanım tamponu kullanan pencere sayısını gösterir. `gpu_shared_rx` ve `gpu_shared_tx` satır sayar. `quinn_owned_tx` paylaşımlı gönderimlerin sahiplik devredilen alt kümesidir. `gpu_resident_tokens` değerini tüm dizilerdeki üretilen tokenlarla karşılaştır. GPU bekleme, gönderim ve ileri geçiş süreleri iç içe olabilir. Süreleri toplama.

### J12, J15 ve J16 · Karar deneyleri

| Deney | Karşılaştırma | Karar kuralı |
| --- | --- | --- |
| J12 | wgpu ve Rust ash ile aynı kuantize matvec, paylaşımlı tampon, submission ve GPU tamamlanma deneyi | Yerel prototip avantajını gerçek token gecikmesinde doğrula. Desteklenmeyen özellikler için wgpu yolunu koru |
| J15 | Değişken bağlam, erken EOS, iptal ve tekrarlı model yüklemede tepe bellek, iç israf, en büyük boş blok ve tahsis gecikmesi | Sızıntıyı parçalanmadan ayır. Gerçek sürücü verisi ile uygulama havuzu ölçümünü etiketle |
| J16 | Uyumlu PC'de RDMA, uygun NVIDIA sisteminde GPUDirect RDMA, destekli Mac'te Thunderbolt RDMA ve QUIC referansı | Donanım, sürücü, bellek kaydı, erişim yetkisi ve güvenli bağlantı kapanışını doğrula. Wi-Fi üzerinden uygulama kopyalarının azalmasını RDMA olarak raporlama |

**Kabul kaydı** — G1 referansına göre token başına CPU↔GPU geçiş sayısı, iki yönde bayt, host bekleme süresi, ağ paketleme kopyaları, tahsis sayısı, p95 ve tepe belleği birlikte yaz. Sıfır kopya ifadesini yalnızca ölçülen üretici–tüketici sınırı için kullan. Aynı model, giriş, token dizisi ve hata testleriyle doğrula.

## 13. Teslim sırası ve kabul kaydı

**P2 sonrası öncelikler**

**Uygulandı** — Karışık Q4_K/Q6_K projeksiyonları tek ve çok satırlı kalıcı zincire bağlandı. [Sayısal test](../../backends/vulkan/src/attention.rs) tek ve dört satırdaki GQA sonuçlarını üç konum boyunca eşdeğer birleşik ağırlıklarla karşılaştırır. [Entegrasyon testi](../../tests/test_native_model.py) tek ve iki rankta token eşleşmesini, DAG kapsamını, KV iadesini ve pipeline gönderim sahipliğini denetler.

1. Bağımsız RX, GPU ve TX pencereleri uygulandı. C4 performans kabulü açık. Gönderimin bekletildiği bağımlılık testi ve tek pencereyle çıktı karşılaştırması işlevsel kanıttır.
2. Her rankta zincirin seçilmeme nedenini, yuva bekleme süresini ve kopyalanan baytları kaydet. İzleme yürütme yolunu değiştirmemeli.
3. Büyük sözlükte toplu çıktı projeksiyonunu küçük gruplara bölmeyi değerlendir. J11 performans karşılaştırması ve J16 açık. F grubu beklemede.

Aşağıdaki tablo başlangıçtaki bağımlılık sırasını ve kabul için gereken kanıtları gösterir.

| Sıra | Çalışma | Sonraki kararı belirleyen kanıt |
| --- | --- | --- |
| 1 | A1, I1 ve A2 ile tek telefon, tek tablet ve dağıtık referans | İkinci cihaz aynı istek için hız mı, kapasite mi sağlıyor? |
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

## 14. Tasarım kaynakları ve Theta deneyleri

- [Apple MLX ve RDMA araştırması](https://machinelearning.apple.com/research/mlx-distributed-inference) — CPU–GPU senkronizasyonu, farklı bağlamlarda pipeline ve tensor karşılaştırması, parçalı prefill. G7, I2 ve I3 için deney tasarımı.
- [WWDC26 dağıtık MLX sunumu](https://developer.apple.com/videos/play/wwdc2026/233/) — JACCL ile collective katmanının ayrılması, bağlantı topolojisi ve RDMA. H1, H2 ve H8 için mimari referans.
- [MLX](https://github.com/ml-explore/mlx) ve [MLX-LM](https://github.com/ml-explore/mlx-lm) — Ortak bellekte veri ömrü ve model bölme yaklaşımı. G2 ve B1 için kaynak kod incelemesi.
- [EXO](https://github.com/exo-explore/exo) — Cihaz kaynaklarıyla bağlantı maliyetini birlikte değerlendirme. B4 ve F3 için karşılaştırma.
- [Heterojen Mac Studio ölçümü](https://echalupa.com/blog/exo-heterogeneous-mac-studio-cluster) — Aynı cihazlarda farklı iletişim yöntemlerini ve prefill ile decode sonuçlarını ayrı ölçme fikri. Tek kullanıcı deneyini Android için hız hedefi olarak kullanma.
- [Android MemoryInfo](https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo) ve [Vulkan bellek bütçesi](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html) — J2 ve J14 için sistem baskısı ve GPU tahsis sınırları.
- [Android AHardwareBuffer](https://developer.android.com/ndk/reference/group/a-hardware-buffer) ve [Vulkan Android dış belleği](https://docs.vulkan.org/refpages/latest/refpages/source/VK_ANDROID_external_memory_android_hardware_buffer.html) — J6–J8 için paylaşım, biçim ve sahiplik koşulları.

Bu kaynaklar mimari referanstır. Theta kendi GGUF motorunu korur. Apple donanımında ölçülen hızlar Android veya Wi-Fi için kabul eşiği oluşturmaz.
