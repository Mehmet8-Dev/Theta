# P0 kabul ve arıza testleri

## Yerel doğrulama durumu

- **K01 geçti.** [Rust sözleşme testleri](../crates/protocol/tests/contract.rs) sahte worker, sürüm, bütçe, epoch, sabit şema ve loopback gRPC akışını sınar.
- **K02 ve K08 sunucu bölümü geçti.** [Docker senaryosu](../tests/integration/c2-restart.sh) sentetik üyelik, lider devri, yarım işlerin kesilmesi ve etcd ile PostgreSQL kesintilerini sınar. SQLite testi işçi tercihlerini yeniden açıp doğrular. Sertifikalı kayıt ve Ready geçişi K04 kapsamında doğrulandı. Start komutu A5 kapsamındadır.
- **K03 yerel testleri geçti.** [PC eşleştirme testi](../tests/integration/pairing.py) ve infer-identity testleri yanlış kökü, davet tekrarını, yenilemeyi ve iptali kapsar. Aktif QUIC sertifika iptali K06 içinde doğrulandı. Fiziksel keşif bekliyor.
- **K04 geçti.** [Linux süreç testi](../tests/integration/membership.py) iki ayrı worker ile hazırlık, iptal, bağlantı kaybı, yeniden kayıt, eski oturumun kapatılması, bellek limiti ve gRPC sertifika iptalini doğrular. [Registry testleri](../crates/cluster/src/lib.rs) geç ve yinelenen heartbeat mesajlarını sınar.
- **K05 geçti.** [Çerçeve testleri](../crates/transport/src/frame.rs) ve [gerçek QUIC soket testleri](../crates/transport/src/tests.rs) boyut taşması, sahte rank, yanlış sertifika, geçersiz sıra ve eksik/fazla byte vakalarını kapsar.
- **K06 geçti.** [C2 plan testleri](../apps/c2-server/src/plan.rs) gecikmiş rapor ve başarısız doğrulamayı, [entegrasyon senaryosu](../tests/integration/c2-restart.sh) tekrarlanan Start/Cancel ile aktif sertifika iptalini sınar. PostgreSQL'de üç başarılı, bir iptal ve bir başarısız veri koşusu, toplam yedi doğrulanmış tur gözlendi.
- **K07 çalıştırılamadı.** ARM64 debug APK, APK imza kontrolü, Flutter analizi ve widget testi geçti. ADB cihaz listesi boş. Fiziksel şarj, bellek, kilit ve süreç ölümü bekliyor.
- **K08 geçti.** [Gerçek C2 çökme testi](../tests/integration/web.py) çalışan `5d2318abdf31a17f9d3adc3a71e25719` koşusunda C2'yi öldürdü. Epoch 2 eski Start isteğini reddetti. PostgreSQL'de dört katılımcıyla tek Interrupted kayıt doğrulandı.
- **K09 geçti.** [Chromium testi](../apps/dashboard/check.mjs) ile `fc214f8b350f9a2163890af97f2be4bd` koşusunda 401, 403, eşleştirme, sayfa yenileme, çift tıklama, kesilen SSE, yeniden bağlanma, tek geçmiş kaydı ve çıkış doğrulandı.
- **K10 fiziksel test çalıştırılamadı.** Linux kontrol deneyinde merkez ve dört eş ile `e3fc37cb0968d3e2ad3fa9efc1274310` koşusu eş kaybında Failed oldu. Merkez ve kalan üç eşle `dbdfd7731b9dae5bea9e70e102a62428` tamamlandı.
- **K11 kısmi.** [N0](research/wifi6.md) altı planla doğrulandı. Telefon ve tablet olmadan N1–N5 ve cihaz grubu seçimi yapılamadı. P0 açık.

## Test matrisi

Her kanıtla birlikte sürüm, koşu kimliği, beklenen ve gözlenen sonuç tutulur. Gerçek mobil testlerin yerini simülasyon alamaz.

| Kod | Ortam ve işlem | Geçiş ölçütü |
|---|---|---|
| K01 | Entegrasyon. Geçerli mesajı geri oku, sonra farklı ana sürüm ve kaldırılmış alan örneği gönder. | Kimlik ve birimler korunur. Uyumsuz istek yürütülmez. Şema denetimi numara tekrarını yakalar. |
| K02 | Entegrasyon. Boş depolara migration uygula, cihaz eşleştir, servisleri yeniden başlat. | Tek kalıcı cihaz kaydı vardır. Yeni heartbeat olmadan Ready görünmez. |
| K03 | Entegrasyon. Sahte keşif, yanlış kök, süresi dolmuş QR, ikinci kullanım, iptal edilen sertifika ve farklı QUIC kimliği dene. | Yetkisiz üye veya veri aktarımı sayısı sıfır. Geçerli cihaz her iki kanalda kabul edilir. |
| K04 | Dağıtık. İki worker bağla, birini kes ve eski session ile geç heartbeat gönder. | Lease bitince Offline, plan dışında. Yeniden kayıt tek etkin oturum oluşturur. |
| K05 | Entegrasyon. 8 KiB ve 16 MiB aktar, sonra taşan shape, erken FIN, fazla byte ve sahte rank gönder. | Geçerli iki yük byte düzeyinde aynı. Hatalılar reddedilir. Rezervasyon bütçeyi aşmaz. |
| K06 | Arıza. Tampon doluyken iptal et, aynı isteği tekrar gönder, eski sonucu geciktir. | Tek terminal kayıt. İptal zaman aşımı içinde tüm rezervasyonlar bırakılır. Geciken paket sonucu değiştirmez. |
| K07 | Android. Şarj koşulu, bellek sınırı, ekran kilidi ve süreç ölümü dene. | Yerel limitler korunur. Devam edemeyen worker zamanında çıkarılır. Kullanıcı tekrar başlatabilir. |
| K08 | Arıza. etcd erişimini kes, aktif C2'yi öldür, yeniden başlat ve eski epoch ile Start gönder. | Sahiplik kaybında yeni plan yok. Eski dönem reddedilir. Yarım iş Interrupted olur. |
| K09 | Web. Oturumsuz yazma, çift tıklama, sayfa yenileme ve SSE kesintisi dene. | Yetkisiz yazma yok. Tek run_id ve doğru nihai durum. Hassas içerik loglarda görünmez. |
| K10 | Fiziksel. PC ve dört mobil cihazı eşleştir. Birini aktif turdan çıkar. Ardından yeni grupla başlat. | İlk koşu sahte başarı üretmez. Yeni koşu farklı kimlikle tamamlanır. Katılımcı listeleri saklanır. |
| K11 | Fiziksel. N0–N5 serilerini uygula ve özet tablosunu ham veriden yeniden üret. | Grup, gerçek bağlantılar, hata paydaları ve süre dağılımları bulunur. ADR-05'e ölçüm kararı işlenir. |

## İlk demo akışı

1. C2 ile PC worker'ı başlat. Panelde tek hazır worker ve işlenebilir kaynak bütçesi görünür.
2. Telefonda QR okut, PC'den onayla. Panelde iki worker görünür.
3. 8 KiB testini başlat. Byte doğrulamasını ve tur süresini aynı run_id ile gör.
4. 16 MiB testinde iptal et. Tamponların bırakıldığını kontrol et.
5. Diğer iki telefon ve tableti ekle. Bağlantı kaybı ile K10'u göster. N2 özetini dışa aktar.

**Kapanış kaydı** • Her K kodu için geçti, kaldı veya çalıştırılamadı durumu, kanıt yolu ve varsa engeli yaz. Bir zorunlu fiziksel test eksikse P0 açık kalır. Bu belge Cargo iskeletinin derleme kontrolünden bağımsızdır.

## A5 yerel kabul koşusu

Linux, debug derlemesi, gerçek UDP loopback soketleri, Quinn/mTLS. [Sürücü](../benchmarks/network/run.py) ile alınan ham gidiş dönüş süreleri aşağıda. Ölçüm ilk gönderimden son eşin yanıtına kadar sürer. Bağlantı kurulumu ve içerik doğrulaması hariçtir. Bu kısa koşu veri bütünlüğünü sınar. Wi-Fi performansını veya model hızını göstermez.

| Koşu | Eş sayısı (merkez hariç) | Eş başına yük | Turlar (µs) |
|---|---:|---:|---|
| `0088fba4b4f3c3e7b2b3b6a12e37689e` | 1 | 8 KiB | 1043, 1468 |
| `ecc2c35a8dbe82ef9afeeba973bf7c56` | 1 | 16 MiB | 724010, 603522 |
| `cebbda66f0c74cbf4bb3accec51387b1` | 2 | 8 KiB | 2161, 1169, 11379 |

Testin geçici PostgreSQL ve etcd volume'ları doğrulama sonrasında temizlenir.
