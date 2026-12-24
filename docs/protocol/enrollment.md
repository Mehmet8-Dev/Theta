# A3 · PC üzerinde cihaz eşleştirme

İlk sürümde C2 yönetim komutları PostgreSQL'e doğrudan bağlanır. Her çalıştırmada tek cihaz için geçici bir TLS dinleyicisi açılır. Worker anahtarı istemcide üretilir. [A4 gRPC oturumları](membership.md) yeni sertifika paketlerini kullanır. A5 itibarıyla yeni worker sertifikaları istemci yetkisine ek olarak QUIC sunucusu için worker.infer adını taşır. Önceden eşleşmiş merkez worker sertifikasını yenile. Android için [Keystore eşleştirmesi](../../apps/mobile/README.md) fiziksel doğrulama bekliyor.

## Yerel deneme

[Yerel kurulum](../../infrastructure/docker/README.md) ile PostgreSQL'i başlat ve C2 kabuğunda DATABASE_URL yükle. Linux'ta OpenSSL geliştirme dosyaları ile pkg-config gerekir. Önce her iki programı derle.

```bash
cargo build --locked -p c2-server -p infer-cli
cargo run --locked -p c2-server -- pair 127.0.0.1:18443
```

Operatör terminali geçici JSON yolunu gösterir. Aynı ada sahip SVG dosyası aynı daveti QR olarak içerir. İkinci terminalde proje kökünden JSON yolunu kullan.

```bash
cargo run --locked -p infer-cli -- pair var/ID.invite.json var/worker.pem
```

İki terminaldeki CSR SHA256 değerlerinin tamamını karşılaştır. Eşleşiyorsa operatör terminaline ilk 12 karakteri yaz. C2 yeni node kimliğini bildirir. Bu kimliği iptal için sakla. İstemciye yalnızca imzalı sertifika döner.

Ağ denemesinde loopback yerine PC'nin gerçek LAN adresini kullan. `cargo run -p infer-cli -- discover` üç saniye boyunca `_infer-pair._tcp.local.` adaylarını listeler. Gerektiğinde istemci komutunun sonuna elle IP:port ekle. Adres değişse bile davetteki kök sertifika ile sunucu doğrulanır. mDNS tek başına üyelik sağlamaz. Davet dosyasını yalnızca güvenilen kanaldan aktar.

## Yenileme ve iptal

C2 tarafında yeni davet üret. İstemci tarafında önce yeni dosyanın, sonra mevcut anahtarın yolunu ver.

```bash
cargo run -p c2-server -- renew 127.0.0.1:18443
# İkinci terminal
cargo run -p infer-cli -- renew var/ID.invite.json var/next.pem var/worker.pem
```

Yenileme mevcut sertifika ile mTLS gerektirir. Aynı node için eski sertifika ve yeni sertifika tek SQL transaction içinde değiştirilir. Çıktı oluşturulmadan bağlantı koparsa eski kimlik geçersiz kalabilir. Bu durumda node'u iptal edip yeniden eşleştir.

```bash
cargo run -p c2-server -- revoke NODE_ID
```

## Sınırlar ve testler

- Davet 120 saniye geçerlidir. Beş bağlantı denemesi vardır. Kod doğru girilince operatör onayından önce tüketilir. Zorla kapatmada kalan davet dosyaları geçersizdir.
- Linux referans istemcisi özel anahtarını 0600 izinli PEM dosyasında saklar. C2 kök anahtarı varsayılan olarak `var/ca.pem` altında kalır. Veritabanı ile beraber yedekle. Farklı kökle açılan aynı veritabanı kayıt kabul etmez.
- QR içeriği kök sertifika ve tek kullanımlık kod taşır. Anahtarları, davetleri ve QR görüntülerini yayımlama.
- `cargo test -p infer-identity` yanlış kök, süresi dolmuş davet ve tekrar kullanımı sınar. `tests/integration/c2-restart.sh` geçici PostgreSQL, etcd ve iki yerel süreç ile sertifika yaşam döngüsünü çalıştırır.

İkinci bir bilgisayarı aynı C2’ye eklemek için [Linux PC katılım kılavuzunu](second-pc.md) kullan.
