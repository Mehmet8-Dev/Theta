# Theta | Dağıtık çıkarım performansı

Bu dosya bir mühendislik iş listesidir. İşaretlenmemiş maddeler deney veya geliştirme önerisidir. İlk hedef tek istekte tokenlar arasındaki gecikmeyi düşürmek. İkinci hedef eşzamanlı isteklerde kuyruk süresini sınırlayarak toplam üretimi artırmak. Bu iki hedefi ayrı ölç.

**İlk karar** — Aynı modeli aynı koşullarda yalnızca telefonda çalıştır. İki cihazın en hızlı tek cihazı geçip geçmediğini ölçmeden yeni worker eklemeyi hız kazancı sayma. Model tek cihaza sığmıyorsa kapasite kazanımını ayrıca raporla.

Kapsam Theta'nın kendi GGUF motoru, Android Vulkan worker'ları ve PC üzerinde kontrol düzeyi. PC planı hazırlar ve token kimliklerini metne çevirir. Hesaplama grubuna katılmaz. Deneyler için [çalıştırma kılavuzunu](docs/quick-start.md) kullan. Fiziksel cihaz kayıtlarını, cihaz kimliklerini ve ham izleri Git dışında tut. Loopback testlerini ayrı raporla.

## 1. P0 — Kritik yolu ölç

[Stage döngüsü](crates/inference/examples/stage/main.rs) ve [matris işlemleri](crates/inference/examples/stage/math.rs) üzerinden bir tokenın bağımlılıkları şöyledir.

```text
token(t) → yerel embedding
  → her katmanda
      RMSNorm → Q,K,V → RoPE → KV yazımı ve attention → yerel çıkış projeksiyonu
      → All-Reduce → residual → RMSNorm → gate/up → SwiGLU → down
      → All-Reduce → residual
  → rank 0 son norm ve logits → greedy seçim → token onayları
  → token(t+1) → sonraki decode adımı
```

TinyLlama 1.1B, 22 katman ve 2.048 gizli boyutta her konum için 44 mantıksal All-Reduce var. Beş giriş tokenı ve EOS olmadan 100 çıktı için son çıktı tekrar işlenmez. Toplam 104 konum × 44 = **4.576** işlem. İki rank aynı işlemi sayar. Sayaçları toplama.

İki rank karşılıklı FP32 vektör gönderir. Tek yönde işlem başına 2.048 × 4 = 8.192 bayt. Bu örnekte rank başına 35,75 MiB gönderim ve aynı miktarda alım beklenir. Bu hesap yalnızca aktivasyon yükünü kapsar. QUIC başlıkları, kontrol mesajları ve yeniden iletimleri UDP sayaçlarıyla ayrıca incele.

### İzleme sözleşmesi

- [ ] Her olaya plan sürümü, epoch, istek ve sıra kimliği, KV konumu, katman, işlem, rank, akış, tampon nesli ve bayt sayısı ekle. Aynı işin gönderme, alma ve GPU olaylarını tek kimlikle ilişkilendir.
- [ ] Yerel monoton saatle kuyruğa giriş, hazır olma, CPU başlangıcı, GPU submit, GPU başlangıç/bitiş, sonucu okuma, ağ yazımı, ilk/son bayt, toplama bitişi, token seçimi, onay ve istemciye teslim anlarını işaretle.
- [ ] Cihazların saatlerini doğrudan çıkarma. Yerel süreleri ve mesaj sırasını kullan. Çapraz zaman çizelgesi gerekiyorsa saat ofsetini ve hata aralığını tekrarlı çift yönlü ölç. Belirsizlik büyükse tek yönlü ağ süresi bildirme.
- [ ] Sabit boyutlu yerel halka tamponu kullan. Sıcak döngüde JSON biçimlendirme, dosya yazımı ve global kilit alma. Düşen olayları say. İzleme açık ve kapalı koşuları karşılaştır.
- [ ] Her adımda son tamamlanan bağımlılıktan geriye yürü. Aynı anda çalışan CPU, GPU ve ağ sürelerini üst üste ekleme. En uzun zinciri çıkar ve açıklanamayan süreyi ayrıca göster.

| Bugünkü sayaç | Ne kapsıyor | Ayrıştırılacak maliyet |
| --- | --- | --- |
| `forward_ns` | Yerel hesaplama ve sonuç toplama | Operatör, katman, CPU, GPU bekleme, çıktı başlığı |
| `gpu_dispatch_ns` | Host tarafında ölçülen GPU çağrıları | Submit, kuyruk, kernel ve readback. Bu süre forward ile örtüşür |
| `transfer_wait_ns` | Gönderme ve eşin sonucunu bekleme | Eşin geç hazır olması, taşıma, kuyruk ve kopya |
| `token_sync_ns` | Token protokolünde geçen yerel süre | Eşte seçim bekleme, dağıtım, ACK dönüşü |
| `udp_bytes` | Taşıma sayaçları | Faydalı yük, protokol ek yükü, yeniden iletim |

**Çıkış ölçütü** — Yavaş bir token için hangi rank, katman ve bağımlılığın gecikmeye ne kadar katkı yaptığını izden gösterebil. Uzun beklemeyi otomatik olarak Wi-Fi gecikmesi sayma.

## 2. P0 — Senkronizasyon ve iletişim maliyeti

[Profile::exchange](crates/inference/examples/stage/main.rs) önce yerel katkıyı gönderir, sonra eşin vektörünü alır. Kısmi sonuçlar toplanır ve residual bir kez eklenir. Aynı konumdaki FFN, attention toplamına bağımlıdır.

- [ ] Gerçek QUIC ve mTLS yolunda 104 B, 1, 4, 8, 16 ve 32 KiB ile tek yönlü akış, ping-pong ve eşzamanlı çift yönlü aktarımı ayrı ölç. Bağlantı kurulumunu sıcak akıştan ayır. p50/p95/p99, RTT, kayıp, yeniden iletim ve akış kontrolünde beklemeyi kaydet.
- [ ] Hesaplamasız iki rank ile 44 ardışık 8 KiB değişimini tekrarla. Sonra tek tarafa kontrollü 1/3/5 ms gecikme ekle. Profilde taşıma gecikmesiyle eş beklemesinin ayrıştığını doğrula.
- [ ] Her işlem için akış açma maliyetini ölç. Uzun ömürlü, çerçevelenmiş akış ve önceden ayrılmış gönderme/alma tamponlarıyla karşılaştır. Bir kayıp sonraki bağımsız işi bloke ediyor mu izle.
- [ ] FP32 referansını koru. FP16 aktarımı ayrı deneyde dene. Paketleme/dönüştürme süresini ve logits hatasını ölç. Küçük mesajlarda yarıya inen bayt sayısının gecikmeye etkisini doğrula.
- [ ] Aynı aşamaya gelen bağımsız dizileri birleştirirken azami bekleme süresi koy. Tek isteği paket dolsun diye bekletme. Bağımlı katmanların toplamalarını atlama.
- [ ] İkiden fazla rank desteği için önce gerçek yük boyutunda ağaç, halka, merkezli toplama ve küçük bağımsız grupları karşılaştır. Ortak Wi-Fi kanalındaki çekişmeyi eşzamanlı trafik altında ölç. Bugünkü tensor yolu iki rank ile sınırlı.

**Karar** — Her değişiklikte kritik yol üzerindeki açıkta kalan iletişim süresi, p95 token aralığı, CPU kullanımı ve doğruluğu birlikte karşılaştır.

## 3. P0 — Worker gücüne göre sharding

[Planlayıcı](theta_model/plan.py) iki rank için ilk cihazın payını `--tensor-percent` ile seçebiliyor. Mevcut oran attention ve FFN için ortak. Yüzde, bölünen matrislerin payıdır. Embedding, normlar, KV ve rank 0 çıktı başlığı toplam maliyeti değiştirir.

- [ ] Worker katıldığında gerçek backend, kuantizasyon türü, matris boyutu, bağlam ve batch boyutunda sıcak ölçüm yap. Q/K/V, attention, output, gate/up, down, logits ve kopyaları ayrı profille. Reklam edilen TOPS değerlerini toplama.
- [ ] Her aday dilim için süre tablosu çıkar. Yarı genişlikte matrisin yarı sürede hesaplanacağını varsayma. Sabit dispatch ve bellek maliyetlerini ayrıca modelle.
- [ ] Önce bellek kontrolü yap. Yerleşik ağırlıklar, tekrarlanan tablolar, KV, geçici aktivasyonlar, ağ tamponları ve sürücü payını hesaba kat. FP32 KV için bayt hesabı `2 × 4 × yerel KV başlığı × başlık boyutu × katman × ayrılmış konum`.
- [ ] GQA gruplarını bölmeden attention payını seç. Dört KV başlığı için 3/1 dağılımı 24/8 sorgu başlığı verir. FFN payını ayrı ara. Gate ve up satırlarıyla down sütunları aynı kanal aralığını kullanmalı.
- [ ] 5.632 kanalı 256'lık bloklarla dağıtırken %75 için 11 katmanda 16, diğer 11'inde 17 blok ver. FFN deneylerinde ayrıca 17/5, 18/4 ve 19/3 sabit blok dağılımlarını bellek sınırından geçir. Ağırlıkları yeniden kuantize etme.
- [ ] Her aday için katman başına `max(attention süreleri) + açıkta kalan değişim + max(FFN süreleri) + açıkta kalan değişim` hesapla. Embedding, çıktı başlığı ve token protokolünü ekle. Eş beklemesini ikinci kez sayma. En iyi adayları fiziksel ölçümle sırala.
- [ ] Seçeneklere tek worker, pipeline, tensor ve bağımsız istek gruplarını dahil et. On cihaz bağlıyken onunu da tek isteğe atama. Gecikme hedefi için en hızlı uygun grubu, toplam kapasite için bağımsız grupları değerlendir.
- [ ] Isınma, frekans düşüşü, ağ bozulması ve bellek baskısını kayan pencerede izle. Tek sıçramada plan değiştirme. Beklenen kazanç kalan üretimde yeniden yükleme ve KV taşıma maliyetini aşmalı. İlk sürümde değişimi istek sınırında uygula. Aktif KV'yi farklı plana sessizce taşıma.

**Çıkış ölçütü** — Plan seçimi için tahmin, gerçek ölçüm, reddedilen aday ve gerekçesini kaydet. Eşit bölme, elle %75 ve en hızlı tek cihazla aynı koşullarda karşılaştır.

## 4. P0 — Son cihazı bekleme ve token birleştirme

Üç farklı maliyet var. Her biri için ayrı sayaç ve deney kullan.

| Yol | Gerçekte taşınan veri | Bekleme noktası |
| --- | --- | --- |
| Tensor | Katman içindeki kısmi vektörler | İki rank aynı residual'a ulaşır. Her katmanda iki toplama gerekir |
| Pipeline | Son aşamanın gizli durum vektörü | Son cihaz aktivasyonu rank 0'a geri yollar. Çıktı projeksiyonu rank 0'da çalışır |
| Ortak çıkış | Seçilmiş tek token kimliği ve onaylar | Rank 0 greedy seçim yapar. [agree_token](crates/transport/src/matrix.rs) tüm eşlerin ACK mesajını bekler |

PC, [runtime](theta_model/runtime.py) üzerinden kimlikleri alıp metne dönüştürür. Worker'lar aynı konum için ayrı ayrı tamamlanmış tokenlar üretmez. PC'ye metin birleştirmeyi vermek katman bağımlılıklarını kaldırmaz. Standart otoregresif üretimde sonraki kesin token önceki seçime bağlıdır.

- [ ] Son katman bitişi, son aktivasyonun dönüşü, logits, argmax, kimliğin gönderimi, her ACK ve ilk istemci baytını ayrı zamanla. En yavaş ACK sahibini kaydet. ACK yolunun tamamı ortadan kalksa kazanılabilecek süreyi kritik yoldan hesapla.
- [ ] Pipeline deneyinde son norm, çıktı matrisi ve greedy seçimi son aşamaya taşımayı dene. Gizli vektör yerine token kimliğini döndür. Bağlı embedding ağırlıklarının ikinci kopyası, son cihazın GPU hızı ve bellek sınırını hesaba kat.
- [ ] Çıktı matrisi sözlük satırlarına bölünürse her rank yerel en iyi skoru ve global token kimliğini gönderebilir. Greedy seçimde eşit skorda küçük kimliği seç. Olasılıksal örneklemeyi bu yöntemle genelleme.
- [ ] ACK beklerken bağımsız istekleri yürüt. Deneysel olarak ACK'yi sonraki veri çerçevesine bağlamayı değerlendir. EOS ve son token için açık onay, zaman aşımı ve geri alma yolu tasarla. Onaylanmamış tokenı kesin çıktı olarak yayınlama.
- [ ] Geciken, yinelenen, yanlış sıradaki veya eski epoch'a ait onayları enjekte et. Aynı konum iki kez yayınlanmamalı. Worker kaybında eski oturum kapatılmalı ve ilk hata nedeni korunmalı.

## 5. P0 — Bağımsız işlemleri bekletmeden çalıştır

Hazır işi bağımlılık sayacına göre seç. Bir ağ beklemesi tüm çalışma döngüsünü durdurmasın. Aynı bağlantıyı birden çok görevin kontrolsüz okumasına izin verme.

| Başlatılabilecek iş | Gerekli koşul | Korunacak sınır |
| --- | --- | --- |
| Eşten veri alma | Plan ve mesaj kimliği biliniyor | Sonuç yalnızca doğru sıra ve katmanda tüketilir |
| Q/K/V veya gate/up | Ortak normalize girdi hazır | Fused kernel ile ayrı kuyrukları kıyasla |
| İstek B'nin GPU işi | A iletişim bekliyor, B'nin girdisi hazır | KV ve geçici tamponlar ayrık |
| Sonraki prefill parçası | Girdi tokenları biliniyor | Causal mask ve KV yazma sırası korunur |
| PC'de metne çeviri ve telemetri | Onaylı token hazır | Yavaş tüketici için sınırlı kuyruk |
| Sonraki decode konumu | Önceki token seçildi | Tahmini iş ayrı KV alanında doğrulanır veya geri alınır |

- [ ] Tek bir alıcıyla mesajları `epoch / sıra / konum / katman / işlem` anahtarına göre yönlendir. Mevcut ortak tick sırasını değiştirmeden önce bütün rank'larda aynı işin aynı kimliği alacağını doğrula.
- [ ] Ağ, CPU hazırlığı ve GPU submit için sınırlı kuyruklar kur. Bloklayan sürücü çağrılarının ağ görevini bekletmesini önle. Kuyruk derinliği, iş yaşı, boşta geçen süre ve geri basıncı ölç.
- [ ] Çift tampon kullan. GPU yazımı, ağ okuması ve alıcı tüketimi bitmeden tamponu yeniden kullanma. Fence veya timeline semaphore ile bağımlılıkları belirt. Uçuşta 1, 2 ve 4 iş için bellek ve gecikmeyi kıyasla.
- [ ] Birleşik süreyi aynı işin sıralı süresiyle karşılaştır. Örtüşme kazancını `T_sıralı − T_örtüşen` olarak raporla. Yalnızca işin başka kuyruğa taşınması kazanç sayılmaz.
- [ ] İptal ve bağlantı kopmasında bekleyen görevleri uyandır. Tamponları güvenli bitişten sonra iade et. Eski completion olayının yeni planın tamponuna yazamadığını doğrula.

## 6. P1 — Continuous batching ve istek adaleti

[Sunucu kuyruğu](theta_model/server.py) aktif üretime istek kabul edebiliyor. Stage uygun koşullarda dört tick'te bir kabul soruyor. Tensor yolunda mikro gruptaki işler sırayla işleniyor. Mevcut döngüde tamamlanan dizinin cache'i temizleniyor fakat ayrılan kapasite geri eklenmiyor. Sunucu sonuçları grup üretimi döndüğünde teslim ediyor.

- [ ] Her istek için benzersiz kimlik, KV rezervasyonu, aktif konum, çıkış sınırı ve iptal durumu tut. EOS, limit, hata veya iptalde rezervasyonu tam bir kez geri ver. Boş slotu yeni nesil kimliğiyle tekrar kullan.
- [ ] Sıra bazlı tamamlanma olayı ekle. İlgili rank'ların doğrulaması tamamlanınca kısa isteğin sonucunu teslim et. Son grup raporuyla çelişki ve çift teslim testlerini ekle.
- [ ] Kuyruk başındaki büyük istek sığmıyorsa sığan küçük isteği seç. Büyük isteğin aç kalmasını önlemek için yaş ve bekleme sınırı kullan. Her kabul kararını diğer rank'lara aynı sırada bildir.
- [ ] Uzun prefill'i parçalara ayır. Her turda decode için bütçe ayır. Parça boyutu, token bütçesi ve etkin sıra sayısını ayrı değiştir. Hybrid yolundaki tek iş sınırını ayrıca doğrula.
- [ ] Aynı katman ve uyumlu şekillerdeki farklı istekleri tek GPU çağrısına topla. Sıralı GEMV ile batched GEMV/GEMM'i karşılaştır. KV adreslerini ve maskeleri dizi bazında tut. Paket dolmasını beklemek için süre sınırı koy.
- [ ] 1/2/4/8 eşzamanlı istemci, düzensiz geliş, uzun ve kısa istek karışımı, erken EOS, iptal ve yavaş istemci dene. Önce 128 konum bütçesine sığan örnekler kullan. Daha büyük bağlamları ayrı seri olarak raporla.

**Kabul testi** — Uzun A sürerken B katılır, tamamlanır ve cevabını alır. C, A bitmeden B'nin bıraktığı kapasiteyi kullanır. Tek başına çalışan B ile tokenları karşılaştır. Kuyruk süresi, her isteğin TTFT ve p95 token aralığı, toplam token/s, en uzun bekleme ve en yüksek KV kullanımı raporlanır.

## 7. P1 — Düşük seviyeli CPU, GPU ve bellek analizi

- [ ] **Vulkan zaman çizelgesi** — Desteklenen cihazlarda timestamp query kullan. Timestamp geçerli bitlerini ve zaman birimini kontrol et. Sürücü çağrısı ile gerçek GPU süresini ayır. Her dispatch sonrası host bekleme, komut tamponu yenileme ve descriptor güncelleme sayısını çıkar.
- [ ] **Bellek trafiği** — Operatör başına okunan ağırlık, KV, ara çıktı ve CPU↔GPU kopya baytlarını say. Aynı fiziksel belleği paylaşan Android cihazlarda map, flush, invalidate ve sahiplik geçişlerini izle. Sıfır kopya iddiasını sayaçlarla doğrula.
- [ ] **Kuantize kernel** — Q4_K ve Q6_K blok çözme, ölçek okuma, dot product ve indirgemeyi ayrı ölç. Gerçek shard genişliklerinde workgroup boyutu, subgroup desteği, hizalı yükleme ve register baskısını tara. Kuyrukta kalan son eksik iş grubunu incele.
- [ ] **Birleştirme** — Mevcut QKV ve SwiGLU yollarının hangi ağırlık türlerinde devreye girdiğini say. RMSNorm, residual ekleme ve GPU argmax deneylerinde azalan ara yazımları, ilave register kullanımını ve sayısal farkı ölç.
- [ ] **CPU** — Token başına allocation, serbest bırakma, memcpy, context switch, kilit bekleme ve sistem çağrılarını profille. Geçici vektörleri yeniden kullan. Android üzerinde izin varsa Perfetto ve simpleperf ile sürücü ve CPU zamanlarını ilişkilendir.
- [ ] **Bant genişliği** — Operatörün tahmini minimum baytını süresine böl. Aynı cihazdaki sürdürülebilir bellek kopyalama ve matris mikro testleriyle karşılaştır. Tahmini etkin bant genişliğini fiziksel DRAM sayacından ayrı göster.
- [ ] **Termal kararlılık** — Soğuk başlangıç ve uzun süreli çalışmayı ayır. GPU/CPU frekansı, pil sıcaklığı, şarj durumu, DVFS ve erişilebiliyorsa enerji/token kaydet. İlk ve son çeyrekteki gecikme kaymasını raporla.

## 8. Deney sırası ve karar kaydı

| Sıra | Deney | Sorulan soru |
| --- | --- | --- |
| 1 | Telefon tek başına, tablet tek başına, pipeline, TP 50/50, TP 75/25 | İkinci cihaz ne kazandırıyor? |
| 2 | Ağ mikro testi, operatör süreleri ve gecikme enjeksiyonu | Kritik yolun hangi bölümü baskın? |
| 3 | Attention sabit, FFN blok payı değişken | Yük dağılımı eş beklemesini azaltıyor mu? |
| 4 | Aynı planla sıralı ve örtüşen yürütme | Ağ maliyetinin ne kadarı gizleniyor? |
| 5 | Son aşamada seçim, ACK ve kernel deneyleri ayrı ayrı | Hangi değişiklik uçtan uca kazanç sağlıyor? |
| 6 | Sürekli istek kabulü ve bağımsız worker grupları | Toplam kapasite artarken kısa istek korunuyor mu? |

**Referans koşulu** — TinyLlama 1.1B Chat Q4_K_M, aynı dosya SHA-256 özeti, `Once upon a time`, greedy, bağlam 128, en çok 100 çıktı, tek istek, pencere 1. Kurulum, model yükleme, prefill, decode ve kapanışı ayır. Aynı GPU backend'ini, cihaz sırasını ve ağ koşullarını kaydet. EOS erken gelirse gerçek çıktı sayısını yaz.

**Ölçüm önerisi** — Önce ısınma yap, ardından koşu sırasını değiştirerek yapılandırma başına en az beş tekrar al. Medyanı, koşular arası dağılımı ve ham örnek sayısını ver. Tek koşudaki 99 token aralığında p99 neredeyse en kötü örnektir. Kuyruk gecikmesi hakkında güçlü sonuç için daha uzun seri topla.

- İlk token süresi, isteğin kabulünden ilk onaylı tokena kadar ölçülür. API kuyruğu ve cihaz içi TTFT ayrı tutulur.
- Decode hızı, en az iki çıktı varsa `(N − 1) / (son token zamanı − ilk token zamanı)`.
- Uçtan uca hız, gerçek çıktı sayısı / istemcinin beklediği duvar süresi. Çoklu istekte toplam çıktıyı ortak zaman aralığına böl.
- Doğruluk için giriş kimlikleri, çıkış kimlikleri, EOS ve sıra numaralarını karşılaştır. İlk sapmada katman çıktısı, KV konumu ve en yüksek iki logit arasındaki farkı kaydet.
- Değişikliği kabul etmeden önce kazancı tekrarlar arasındaki oynaklıkla karşılaştır. p95/p99, tepe bellek, doğruluk ve hata sonrası kaynak iadesindeki gerilemeleri açıkça yaz.

### Her deney için doldur

```text
Hipotez ve değiştirilen tek parametre
Kod sürümü, yerel fark, model özeti, cihaz ve sürücü koşulları
Referans plan, aday plan ve rank başına bellek bütçesi
Tekrar sayısı, örnek sayısı, izleme maliyeti
TTFT, decode token/s, toplam token/s, p50/p95/p99
Kritik yol, hesaplama, görünür ağ beklemesi, ACK, kopya baytları
Token eşleşmesi, hata enjeksiyonu, kalan rezervasyonlar
Karar, gerekçe, geri alma koşulu ve sonraki deney
```
