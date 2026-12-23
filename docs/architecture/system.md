# Sistem sınırları ve durum sahipliği

İlk kurulumda tek PC, bir GTX 1650 4 GB ve dört Android cihaz öngörülür. PC RAM'i, mobil SoC'ler, sürücüler ve gerçek ağ bağlantıları çalışma anında kaydedilir. Wi-Fi 6 desteği modem için biliniyor.

```mermaid
flowchart TD
    UI[React paneli] -->|HTTPS ve SSE| C2[PC / Rust C2]
    App[Flutter] -->|Komut ve olay| Mob[Android Rust worker x4]
    C2 --> PG[(PostgreSQL)]
    C2 --> E[(etcd)]
    PC[PC Rust worker] <-->|gRPC mTLS| C2
    Mob <-->|gRPC mTLS| C2
    PC <-->|QUIC mTLS| Mob
    Mob --> DB[(Yerel SQLite)]
```

## Sorumluluklar

- **C2** üyeliği ve yetkileri kontrol eder, değişmez bir katılımcı listesiyle plan üretir, başlangıç ve bitişi kaydeder. Tarayıcıdan ham tensor, shell komutu veya serbest dosya yolu kabul etmez.
- **PC worker** ilk yıldız topolojisinin veri merkezidir. Sentetik yükü üretir, yanıtları doğrular ve ölçümleri C2'ye iletir. İleride reduction ve sampling burada çalışabilir. C2 ile aynı PC'de ayrı süreç olması performans hesabında önemlidir.
- **Android worker** kullanıcı limitlerini yerel olarak da uygular. C2'nin talebi limiti aşarsa görevi reddeder. Rust tamponları Flutter heap'ine taşınmaz. İstemci rolüyle web API'sine erişim, worker sertifikasının operatör yetkisi kazanmasını gerektirmez.
- **Kütüphaneler** için bağımlılık yönü uygulama → koordinasyon → alan tipleri şeklindedir. Ağ ve depolama adaptörleri uygulamada bağlanır. Scheduler gRPC nesnesi, GGML pointer'ı veya SQL bağlantısı almaz. Telemetry kapalıyken yürütme semantiği değişmez.

## Tek doğruluk kaynağı

| Depo | Yetkili kayıt | Kaybında davranış |
|---|---|---|
| PostgreSQL | nodes, certificates, runs, run_members, benchmark_samples, audit_events | Yeni yetkilendirme ve koşu kabulünü kapat. Sonucu kaydedilemeyen koşuya başarı dönme. |
| etcd | leader, bağlı session lease'leri, güncel epoch | Sahiplik doğrulanamıyorsa yeni plan gönderme. Süresi dolan çalışmayı durdur. |
| Worker SQLite | yerel limitler, son görülen epoch, cihaz tercihi, cache indeksi | Yeniden eşleşme veya doğrulanmış yeniden oluşturma. Kimliği kopyalayarak kurtarma yapma. |
| İşletim sistemi anahtar deposu | cihaz özel anahtarı ve C2 tarafında korunan imza anahtarları | Anahtar kaybında eski yetkiyi iptal et, tekrar eşleştir. |
| RAM ve yerel dosyalar | sınırlı tampon havuzu, ileride KV cache ve hash ile doğrulanan GGUF parçaları | Tamponları bırak, eksik parçayı tekrar doğrula. KV kaybında aynı token adımına körlemesine dönme. |

Aynı cihazın üç farklı bilgisi ayrı kalır. PostgreSQL eşleşmiş olduğunu, etcd şu an bağlı olduğunu, worker ise çalışmaya hazır olduğunu söyler. Üç koşul da gerekir. Heartbeat başına SQL yazma. Kullanıcı tercihiyle bildirilen limitin ve ölçülen kullanılabilir kapasitenin en küçüğünden emniyet payını düş.

## Yeni koşu ve kopma

1. C2 lider lease'i altında monoton epoch tahsis eder. Yeniden başlatmada PostgreSQL'deki kalıcı en yüksek dönemle uzlaştırır. Eski veya belirsiz epoch ile iş kabul etmez.
2. Operatör isteği için benzersiz bir request_id ve plan özeti kaydedilir. Aynı içerikli tekrar önceki run_id'yi döndürür. Farklı içerik aynı kimlikle reddedilir.
3. Worker'lar aynı planı hazırlayıp bellek ayırır. Tümü hazır olunca Start gönderilir. Süre aşımında hazırlanan kaynaklar serbest bırakılır.
4. Katılımcı kaybı aktif grubu geçersiz kılar. C2 iptal yayınlar, worker yerel süre sınırıyla tamponu geri alır. Küçülen grup yeni run_id alır.
5. C2 beklenen tüm doğrulamaları aldıktan sonra sonuçları ve terminal durumu aynı SQL transaction'ında kaydeder. UI tamamlandı olayını bundan sonra alır.
6. Başlangıçta yarım kalan işler Interrupted olur. İkinci bir C2 aynı anda lider olamaz. PostgreSQL ile etcd arasında atomik transaction varsayılmaz. Çelişkide iş durur ve yeni kayıt gerekir.

**Arıza sınırı** • Tek PC kaybında servis durur. Tek üyeli etcd süreç koordinasyonu sağlar. Fiziksel HA için bağımsız makineler, çoğunluk, PostgreSQL failover ve istemci adresi devri ayrıca tasarlanır. [etcd quorum bilgisi](https://etcd.io/docs/v3.5/faq/)

## Operasyon

Operatör ilk kurulumda PC'den oturum açar. Yerel geliştirmede yönetim dinleyicisi loopback ile sınırlı kalır. LAN paneli için HTTPS ve yetkilendirme zorunludur. PostgreSQL, etcd ve metrik uçları mobil ağa yayımlanmaz. Oturum açma ve cihaz iptali denetim kaydına girer. Kimlik bilgileri, promptlar, aktivasyonlar ve QR içerikleri loglanmaz. Metrik etiketleri işlem türü, sonuç sınıfı ve backend ile sınırlandırılır.
