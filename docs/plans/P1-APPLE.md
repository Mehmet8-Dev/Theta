# P1 · Apple Silicon ve Thunderbolt kümesi

Bu plan [P1-AHTP](P1-AHTP.md#apple-silicon-ve-thunderbolt-kümesi) kapsamındaki Metal GPU, Apple Neural Engine ve Thunderbolt RDMA işlerini tanımlar. İlk hedef, iki fiziksel Mac Studio üzerinde aynı GGUF modelinin tek isteğini çalıştırmaktır. Tek dizi decode önceliklidir. Büyük model kapasitesi ve eşzamanlı istek hacmi ayrı kabul sonuçlarıdır. Aşamaların tamamı geliştirme kapsamındadır.

## Mimari karar

Theta model dosyasını, rank yerleşimini, KV sahipliğini ve token kesinleştirmeyi yönetir. MLX-LM’deki katman ve tensor bölümlerinin ayrı yönetilmesi, rank başına gereken ağırlıkların yüklenmesi ve collective grubunun modelden ayrılması örnek alınır. MLX-LM aynı Mac’lerde bağımsız referans olarak çalışır. Theta çalışma zamanı için Python, MLX-LM veya MLX model formatı zorunlu olmaz. [MLX-LM dilim yükleme](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py) · [Apple’ın Mac Studio çıkarım çalışması](https://machinelearning.apple.com/research/mlx-distributed-inference)

- **GPU.** Apple Silicon’a özel `metal:0` backend’i, Metal compute ve kalıcı aygıt kaynaklarını kullanır. Genel Metal compute tabanı yayımlanır. Metal 4 makine öğrenmesi geçişi ve donanıma özgü GPU tensor hızlandırması yetenek olarak ayrı açılır. [Metal compute](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu) · [Metal 4 GPU makine öğrenmesi](https://developer.apple.com/documentation/metal/mtl4machinelearningcommandencoder)
- **NPU.** `ane` seçeneği Core ML üzerinden derlenmiş, desteklenen bir alt grafiği çalıştırır. Apple Neural Engine kullanımı, izin verilen birimlerden çıkarılamaz. Compute Plan ve fiziksel aygıt izi birlikte değerlendirilir. [Core ML compute birimleri](https://developer.apple.com/documentation/coreml/mlcomputeunits) · [Core ML aygıt yerleşimi ve ölçümü](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)
- **Ağ.** Birinci yol Thunderbolt Bridge üzerinden IP ve mevcut TCP/mTLS’dir. İkinci yol Thunderbolt 5 üzerinden Verbs veri aktarımıdır. Apple, macOS 26.2 ve sonrasında uyumlu Apple Silicon Mac’lerde iki taraflı SEND/RECV sunar. Uzak yazma veya okuma komutları planın parçası değildir. Gerçek aygıt, port, QP, iş isteği ve ileti sınırları kurulum sırasında okunur. [Thunderbolt üzerinden IP](https://support.apple.com/guide/mac-help/mchld53dd2f5/mac) · [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
- **Çalıştırma.** Dağıtık model stage’i macOS ARM64 paketine girer. Bir Mac komut satırı üzerinden rank 0 olabilir. Mevcut C2 üyelik akışıyla bütünleşme ayrıca yapılır. Android, Linux ve mevcut TCP yolları aynı model ve protokol sözleşmesini korur.

```mermaid
flowchart LR
  C["Theta koordinatörü"] -->|"mTLS: plan, kredi, onay"| A["Mac A rank"]
  C -->|"mTLS: plan, kredi, onay"| B["Mac B rank"]
  A <-->|"Thunderbolt RDMA veya TCP/mTLS"| B
  A --- MA["Metal GPU ve yerel KV"]
  B --- MB["Metal GPU ve yerel KV"]
  MA -.- NA["İsteğe bağlı Core ML / ANE"]
  MB -.- NB["İsteğe bağlı Core ML / ANE"]
```

## Yapılacaklar ve bitirme koşulları

Önce tek Mac’te Metal ve iki Mac’te TCP. RDMA ve ANE ayrı geliştirme kolları olarak ilerler. Metal ile RDMA ortak tampon doğrulaması, ANE sonucunu beklemeden yapılabilir.

| İş | Uygulama | Bitirme koşulu |
| --- | --- | --- |
| [ ] AP1 · Fiziksel yetenek ve bütçe | Linux’a özgü başlatma, ağ keşfi ve dosya eşleme varsayımlarını çıkar. Mac modeli, SoC, macOS/SDK, Metal ailesi, birleşik bellek bütçesi, Core ML cihazları, Thunderbolt rotaları ve Verbs portlarını ayrı raporla. Her iki uçta açık veri yolu isteği için neden kodu üret. | Aynı cihazın Ethernet, IP üzerinden Thunderbolt ve aktif Thunderbolt RDMA bağlantıları ayırt edilir. Bir kablonun veya Metal aygıtının bulunması tek başına yeterli sayılmaz. |
| [ ] AP2 · Yerel Metal backend’i | `backends/metal` ve [backend seçicisi](../../crates/device/src/lib.rs). Model yüklerken shader ve pipeline nesneleri, GGUF ağırlık tamponları ve çalışma alanları hazırlanır. Önce dense ve Q8_0. Ardından Theta’nın kullandığı paketli biçimler ve dilimli matvec. | Desteklenen ve desteklenmeyen tür ve şekiller açıkça raporlanır. CPU referansına karşı düz projeksiyon, açık biçim dönüşümü ve sınır durumları geçer. |
| [ ] AP3 · Metal’de kalıcı decoder | [Backend sözleşmesine](../../crates/backend/src/lib.rs) norm, RoPE, attention, sayfalı KV, SwiGLU, residual ve greedy seçimini bağla. Ağırlıklar ve KV cihazda kalır. Girdi/çıktı yuvaları, komut kuyruğu ve tamamlanma olayları model ömrüne bağlanır. | Tek Mac’te prefill ve decode aynı KV sahipliğinde ilerler. EOS, iptal, eşzamanlı diziler, bellek baskısı ve aynı anda birden çok istek için sonuç sırası korunur. Gereksiz logits geri okuması ve katman başına genel bekleme kaldırılır. |
| [ ] AP4 · İki Mac ve Thunderbolt IP | [Stage başlatmayı](../../theta_model/runtime.py) yerel süreç ve ADB’nin yanına macOS uzak süreciyle genişlet. Yetkili C2 worker veya açık SSH profili kullan. Rank başına doğrulanmış model parçası, bütçe, plan özeti ve yerel/uzak IPv4 rotası. | İki Mac aynı modeli önce pipeline, ardından desteklenen tensor/FFN bölümüyle çalıştırır. IP üzerinden Thunderbolt ile Ethernet ayrı kaydedilir. Model dosyasının tamamı her ranka taşınmaz. İlk kabul iki Mac arasında GPU üreticiden GPU tüketiciye tek aktivasyon şeridini izler. |
| [ ] AP5 · Taşıma arayüzü | [MatrixLink](../../crates/transport/src/matrix.rs) ve [collective işlemlerinde](../../crates/transport/src/collective.rs) model protokolünü, kontrol kanalını ve veri taşıyıcısını ayır. Sabit tampon aralığı, gönderme/alma sahipliği, sınırlı kredi, iptal ve tamamlanma durumları ortak sözleşmeye bağlanır. | Aynı sıra ve token onayı sözleşmesi TCP ve taklit taşıma üzerinde çalışır. Mevcut paketler sürüm görüşmesiyle TCP’de kalabilir. |
| [ ] AP6 · Thunderbolt 5 RDMA | macOS SDK Verbs arayüzü için dar Rust/C sınırı. RDMA sembollerini ve sürümünü çalışma zamanında denetle. Doğrudan RDMA portlarıyla yönetim IP rotasını ayrı yapılandır. Her doğrulanmış eş için QP ve tamamlanma kuyruğu, model nesli başına kayıtlı sabit TX/RX havuzu. Önceden gönderilmiş alım istekleri ve alıcının açtığı krediyle çift yönlü SEND/RECV. | Rota profili desteklenmeyen Mac’te TCP’ye döner. İki fiziksel Mac arasında gerçek Verbs tamamlanmaları, yük doğruluğu ve sınırlandırılmış kuyruklar doğrulanır. Kısmi, yanlış nesil veya beklenmeyen veri yayımlanmaz. |
| [ ] AP7 · Metal → RDMA → Metal | Tek bir sayfa hizalı, ömrü sabit tahsisi hem Metal hem RDMA’ya kaydetmeyi doğrula. A’nın son GPU operatörü doğrudan TX aralığını yazar. B’nin ilk GPU operatörü alım aralığını doğrudan okur. | İki uçtaki tahsis kimliği ve aralıklar, GPU ve Verbs tamamlanma kayıtları ve kopya sayaçlarıyla eşleşir. Sürücü uyumluluğu doğrulanamazsa ara tamponlu RDMA açıkça raporlanır ve uçtan uca kabul kapanmaz. |
| [ ] AP8 · Dağıtık yürütme ve topoloji | Önce FP32 pipeline, sonra iki ranklı FFN/SUM. Daha sonra 3–4 Mac’te gerçek kablo grafiği üzerinde pipeline, yıldız veya halka. [Yerleşim motoru](../../theta_model/optimizer.py) prefill ve decode’u ayrı modeller. | Tepe bellek, bağlantı, sayısal sıra ve senkronizasyon maliyeti hesaba katılır. Manuel rank/link seçimi korunur. Kolektif için eksik doğrudan kenar, desteklenmeyen RDMA veya açık aktarım hop’u raporlanır. |
| [ ] AP9 · Güvenli kesinti ve geri dönüş | mTLS ile bağlanan oturum ve veri rotası, süre sınırı, eksik tamamlanma, QP hatası ve kablo kopması. Yeni nesilde güvenli TCP/mTLS veya yeniden keşfedilmiş RDMA. | Kısmen alınmış aktivasyon GPU’ya açılmaz. Son doğrulanmış tokenın önekiyle KV yeniden kurulur. Eski neslin tamamlanmaları yeni yuva sahipliğini etkileyemez. |
| [ ] AP10 · Core ML / ANE backend’i | Başlangıçta sabit şekilli bir FFN dilimini GGUF’dan çevrimdışı türetilen ML Program olarak paketle. Metal yolu canlı kalır. Beklenen ve fiziksel olarak gözlenen birim, dönüşüm, kopya ve tahsis maliyetleri ayrı kaydedilir. | Doğruluk, doğrulanmış ANE yerleşimi ve kazanım kriteri birlikte geçer. Zorunlu `ane` isteği doğrulanmış destek yoksa hata verir. `auto` nedenini raporlayarak Metal’e döner. |
| [ ] AP11 · ANE zamanlama ve kalıcı durum | Bağımsız FFN/prefill işi varsa Metal ile örtüştür. Tam katman ve `MLState` yalnız ilk alt grafik başarılı olduktan sonra değerlendirilir. Girdi/çıktı havuzu ve iptal sahipliği belirlenir. | Aynı `MLState` üzerindeki işler seri kalır. Metal–ANE bağlantısı için kopya maliyeti ayrı raporlanır. ANE uçtan uca kopyasız yolu ayrı kanıt gerektirir. |
| [ ] AP12 · Fiziksel kabul ve dağıtım | macOS ARM64 paketleme, GPU yetenek matrisi, macOS/SDK sürümleri, numaralı kablo topolojisi, TCP ve RDMA teşhisi ve rollback. Ölçüm kayıtları depo dışında saklanır. | Aynı iki Mac, tek Mac, iki Mac TCP, ara tamponlu RDMA, doğrulanmış ortak tamponlu RDMA ve ANE açık/kapalı sonuçları ayrı raporlanır. Varsayılanlar yalnız kabulü geçen profillerde açılır. |

Önerilen kullanıcı arayüzü, cihaz seçimi ile ağ seçimini ayrı tutar. `metal:0` ve `ane` hesaplama isteğidir. `auto`, `tcp` ve `tb-rdma` taşıma isteğidir. Zorunlu `tb-rdma` profili donanım veya güvenlik koşulu karşılanmazsa açık hata verir. Otomatik seçim iki ucu doğrular. RDMA etkinleştirme ve Thunderbolt ağ ayarlarını planlayıcı kendi başına değiştirmez. [MLX dağıtık kurulum rehberi](https://github.com/ml-explore/mlx/blob/main/docs/src/usage/distributed.rst)

## Tampon ve güvenlik sözleşmesi

Çıkışın üretildiği Metal tahsisi TX kaydına, uzak RX kaydı da ilk tüketici Metal tahsisine karşılık gelmelidir. Optimizasyon adayı, sayfa hizalı tek bir sanal bellek bölgesini `makeBuffer(bytesNoCopy:...)` ile sarmak ve aynı aralığı Verbs’e kaydetmektir. Metal paylaşımlı bellek ve Verbs kaydı ayrı yeteneklerdir. Bu ikisinin birlikte desteklendiği ve GPU–DMA görünürlüğünün sağlandığı her aygıt profilinde doğrulanır. Kimlik eşleşmesi ile sürücü içi fiziksel kopya kanıtı ayrı kaydedilir. [Metal kopyasız buffer API’si](https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)) · [Metal kaynak senkronizasyonu](https://developer.apple.com/documentation/metal/resource-synchronization) · [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)

1. A, GPU’nun TX yazımının tamamlanmasını ve görünürlüğünü doğrular. Alıcı kredisi olmadan gönderim başlamaz.
2. B, RX yuvasını önceden kaydeder ve alım isteği gönderir. Tamamlanma, beklenen eş, nesil, sıra, tür ve uzunluk denetimleriyle eşleşir. Alım ve gerekli bellek görünürlüğü tamamlandıktan sonra tüketici GPU işi açılır.
3. A’nın TX yuvası yerel gönderim tamamlanmasına kadar ödünç kalır. B’nin RX yuvası, GPU tüketimi sona erene kadar yeniden alıma açılmaz. Token onayı uzak hesaplamanın tamamlanmasını ve plan sırasını ayrıca doğrular.
4. Hata ve kapanışta yeni kredi kesilir. QP iş istekleri ve GPU işleri boşaltılır veya güvenli biçimde iptal edilir. Ardından bellek kaydı ve tahsisler bırakılır. Bir zaman aşımı tek başına yeniden kullanım yetkisi vermez.

TCP/mTLS kontrol kanalı plan, eş kimliği, doğrudan kablo rotası, QP görüşmesi, kredi ve token onayını bağlar. Ham RDMA verisi TLS kanalından geçmez. Ham mod yalnız açıkça seçilen güvenilen doğrudan bağlantıda açılır. Veri gizliliği veya uçtan uca mesaj kimlik doğrulaması gereken profilde varsayılan TCP/mTLS kalır. RDMA üzerinde ayrı koruma uygulanacaksa yerleşik bir protokol ve kitaplık kullanılır. Şifreleme devreye girerse kopya ve bekleme yeniden ölçülür. Başarısız veya eksik veri halinde sıra denetimi ve süre sınırı oturumu kapatır. Otomatik geçiş istek sınırında ya da yeni nesilde onaylanmış önekten kurtarmayla yapılır.

## ANE kapsamı

Dönüşüm manifesti GGUF özeti, rank, katman aralığı, şekiller, veri türleri, dönüşüm sürümü ve kaynak Core ML paketi özetini içerir. İzin verilen şekiller ve işçi başına bellek bütçesi yüklemede kontrol edilir. Geçici tensor ağırlık ve aktivasyon sahipliği profil verisine girer.

İlk sürüm, Metal decode çalışırken yalnız bağımsız işleri ANE’ye verir. Hedef tek token hızına etkisi ölçülmeden ANE, Metal katmanlarının arasına otomatik eklenmez. `MLState` kullanan bir plan kabul edilirse durum her dizi ve nesil için ayrı tutulur. Aynı durum üzerindeki tahminler sırayla yürür. İlk kurtarma yolu, durum kopyalamak yerine kesinleşen önekten yeniden hesaplamadır. [Core ML MLState](https://developer.apple.com/documentation/coreml/mlstate) · [Core ML fiziksel aygıt profili](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)

## Ölçüm ve yayımlama kapıları

- **Doğruluk.** CPU ve tek Metal rank, küçük FP32 referans modelinde ve gerçek GGUF modellerinde karşılaştırılır. Kayıpsız TCP ve RDMA aynı tensor ve token sözleşmesini korur. Düşük hassasiyetli Metal/ANE için tolerans, token sapması ve model seçimi çalıştırmadan önce kaydedilir.
- **Dayanıklılık.** Eş uyumsuzluğu, yanlış şekil ve veri türü, dolu kuyruk, kablo kopması, iptal, eksik alım ve gecikmiş tamamlanma kapsanır. Sıra veya bellek sınırı ihlali varsa ilgili yol varsayılan açılmaz.
- **Performans.** Önce en hızlı tek Mac, sonra aynı model ve istemle iki Mac Thunderbolt TCP, iki Mac RDMA ve geçerli MLX-LM referansı. TTFT, tek dizi decode token/s, p50/p95 token aralığı, örtüşmeyen iletişim beklemesi, kuyruk/kredi beklemesi, kopya baytları, tepe birleşik bellek ve kopya sayısı kaydedilir. Büyük modelin sığması ayrı başarı ölçütüdür. Model, bağlam, ağırlık ve hassasiyet eşleşmiyorsa hız oranı doğrudan çıkarılmaz.
- **Varsayılan seçim.** Tek isteği hızlandırmak için aday, en hızlı tek Mac’ten tekrarlanabilir biçimde yüksek token/s ve kabul edilebilir p95 göstermelidir. Önceki P1 iletişim hedefi, kritik yolda örtüşmeyen beklemenin yüzde 10’un altında olmasıdır. Eksik veya farklı veri ölçülmedi olarak kalır. RDMA ve ANE varsayılanları ayrı ayrı seçilir.
- **Donanım.** AP6–AP9 ve AP12 için en az iki fiziksel Apple Silicon Mac, doğrudan ve uyumlu Thunderbolt 5 kablosu, iki uçta tanınan Verbs portu ve uygun macOS/SDK gerekir. AP10–AP11 için fiziksel ANE izi gerekir. Yerel taklit ve CI, fiziksel kablo veya hız kabulünün yerini tutmaz.


## Uygulama takibi

Aşama tablosundaki kutu, fiziksel kabul dahil tüm ölçüt tamamlandığında kapanır.

[Yazılım durumu, fiziksel kabul ve açık işler](P1-APPLE-TODO.md).

- [ ] AP1: Okunabilir yetenek raporu ve fiziksel rota kaydı.
- [ ] AP2–AP3: Metal stage, yerleşik decoder ve tek Mac doğrulaması.
- [ ] AP4: SSH üzerinden rank yaşam döngüsü ve iki Mac TCP doğrulaması.
- [ ] AP5–AP6: Sınırlı kayıtlı tamponlarla TCP kontrol ve Verbs veri yolu.
- [ ] AP7–AP9: Ortak Metal/Verbs tamponu, topoloji ve kurtarma.
- [ ] AP10–AP11: Core ML/ANE grafiği, aygıt yerleşimi ve zamanlama.
- [ ] AP12: Donanım kabulü ve macOS paketi.
