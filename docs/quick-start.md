# Theta · Hızlı kurulum

Linux x86-64, Python 3.10+, OpenSSL 3, libstdc++, glibc ve Docker Compose v2 gerekir. İlk kurulum PostgreSQL ve etcd imajlarını indirir. Hazır pakette Rust, Node ve Flutter gerekmez. Kurulum kullanıcı hesabında çalışır. Mevcut C2 varsa önce kapat. Daha önce kullanılan kümenin var dizinini ve Docker verilerini koru.

## İlk PC

Paketi açtığın klasörde çalıştır.

```sh
tar -xzf Theta-Linux-x86_64.tar.gz
cd theta
./theta up
```

Birden çok ağ varsa ilk PC’nin LAN adresini açıkça ver. Örneğin `./theta up 192.168.1.20`. Sonraki açılışlarda aynı adres kullanılır. Bu komut Docker servislerini, C2’yi, paneli ve ilk worker’ı başlatır. C2 kendi PC’sindeki worker’ı ilk seferde eşleştirir. İlk terminal açık kalsın. Diğer komutları aynı dizinde ikinci terminalde çalıştır.

- `./theta nodes` ile kayıtlı cihazların durumunu gör.
- İsteğe bağlı panel http://127.0.0.1:18081 adresinde. Operatör anahtarı var/operator dosyasında.
- Ctrl+C ile yerel worker ve C2 kapanır. `./theta deps-stop` yerel PostgreSQL ve etcd'yi verileri silmeden durdurur.
- Sunucuya doğru yalnızca güvenilen LAN üzerinde TCP 18443 (eşleştirme), TCP 18444 (üyelik) ve UDP 19444 (merkez worker) erişimi gerekir. Panel, veritabanı ve etcd yerel kalır.
- var/ altındaki anahtarları ve parolaları kimseye gönderme. Paket güncellemesinde var/ dizinini koru. Her cihaz için ayrı bir davet üret. Aynı anda bir cihaz ekle.

## İkinci Linux PC

İkinci PC’de uyumlu Linux x86-64, tar, gzip ve SSH sunucusu gerekir. Önce normal SSH bağlantısında hedef bilgisayarın parmak izini doğrula. CLI yalnızca bilinen SSH sunucularına bağlanır. Parolasız kullanım için mevcut SSH anahtarını ve ajanını kullanabilirsin.

```sh
./theta add pc mehmet@192.168.1.21
```

Komut ikinci PC’ye yalnızca worker, infer-cli ve lisansı kopyalar. Özel anahtar ikinci PC’de oluşur. C2, SSH üzerinden gelen tam CSR parmak izini TLS isteğiyle karşılaştırır. Eşleşme başarılıysa worker SSH terminalinde başlar. Mevcut worker.pem üzerine yazılmaz. Terminali kapatırsan sonraki bağlantıda `./theta connect mehmet@192.168.1.21` kullan. Bağımsız çalıştırmak için ikinci PC’de `cd ~/.local/share/theta && ./worker-daemon 192.168.1.20:18444 worker.pem` çalıştır. Aynı kimlikle iki süreç açma.

SSH kullanmıyorsan panelden PC davetini indirip önceki manuel yöntemi kullanabilirsin.

## Android ARM64

Aynı yerel ağa bağlan. USB yalnızca ilk kurulum ve davet için kullanılır. Telefonun kilidini aç, USB hata ayıklamasını etkinleştir ve yalnızca güvendiğin bilgisayara izin ver. İlk PC’de Android Platform Tools içindeki adb PATH üzerinde olmalı.

```sh
./theta add android --usb
```

Uygulama yoksa paketteki debug APK kurulur. Eski Theta sürümünü güncellemek gerekirse etkin worker’ı durdurup `./theta add android --update` kullan. Sürümün aynı anahtarla imzalanmış olması gerekir. Birden fazla telefon bağlıysa `adb devices` ile seri numarasını bulup `./theta add android --serial SERI_NO` çalıştır. Davet uygulamanın özel önbelleğine gider. Bu özellik debug paketindeki run-as desteğini kullanır.

Telefonda sunucu adresini kontrol et ve **Katıl** seçeneğine dokun. Terminal ve telefondaki CSR SHA256 değerlerinin tamamı aynıysa ilk 12 haneyi terminale gir. Bellek sınırı ile şarj ayarını kontrol edip **Başlat** seçeneğine dokun. USB kablosu çıktıktan sonra da çalışması için cihaz şarjda kalmalı veya yalnızca şarjdayken çalıştırma ayarı kapalı olmalı. İşin bitince USB hata ayıklamasını kapatabilirsin.

Uygulama kuruluysa kablosuz eşleştirme için `./theta add android` çalıştır. Geniş bir terminal kullan, yazıyı küçültüp QR kodunun tamamını göster. Telefonda **QR ile eşleştir** seç. Aynı parmak izi kontrolünü yap. Davet tek kullanımlık ve 120 saniye geçerlidir. Ekran görüntüsünü paylaşma. Eşleşmiş cihazın tekrar çalışması için yalnızca **Başlat** yeterli.

## Kapsam

Bu paket worker yönetimini ve dağıtık hesaplama testlerini kurar. C6 yerel model API’si ayrı başlatılır. Bağlanan worker’lara GGUF işi otomatik atanmaz. Otomatik sistem açılışı ve kalıcı arka plan servisi Linux’ta kurulmaz.
