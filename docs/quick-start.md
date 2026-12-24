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

Bu paket worker yönetimini ve dağıtık hesaplama testlerini kurar. C6 yerel model API’si ayrı başlatılır. Bağlanan worker’lara GGUF işi otomatik atanmaz.

## Kalıcı Linux kurulumu

Paketi açtıktan sonra LAN adresini kendi bilgisayarına göre değiştir. Tek ağ varsa `--ip` gerekmiyor. `doctor` yerel adresi ve kullanılacak portları denetler. Başka bir cihazdan erişimi veya güvenlik duvarını doğrulamaz.

```sh
./theta doctor 192.168.1.20
./theta install --ip 192.168.1.20 --autostart
export PATH="$HOME/.local/bin:$PATH"
theta service status
theta nodes
```

Kurulum paket önkoşullarını işletim sisteminden bekler. `--autostart` olmadan başlatmak için `theta up` çalıştır. Kurulumdan sonra komutları `./theta` yerine `theta` ile kullan. `~/.local/bin` PATH içinde değilse tam yolu kullan. Kalıcı veriler `~/.local/share/theta-c2/var` altında tutulur. Mevcut bir kurulumun var dizini bulunduğunda bu dizine bağlantı kurulur. Kaynak dizini silme. Aynı Docker projesiyle ikinci C2 açma.

`theta service enable` ve `theta service disable` yerel C2 ile worker’ın açılışta çalışmasını yönetir. Otomatik başlatma ve zamanlayıcı kullanıcı systemd oturumu gerektirir. `loginctl enable-linger` sayesinde oturum açılmadan kullanıcı servisleri çalışabilir. Sistem yetki isteyebilir. Devre dışı bırakma diğer kullanıcı servislerini etkilememek için linger ayarını korur. Günlüğe `journalctl --user -u theta.service` ile bak.

Yeni Linux worker için `theta add pc mehmet@192.168.1.21 --autostart` kullan. Daha önce eşleşmiş bir PC için açık worker terminalini kapatıp `theta connect mehmet@192.168.1.21 --autostart` çalıştır. İkinci PC’de `systemctl --user disable --now theta-worker.service` servisi kapatır. C2 adresini sabitle. Değiştiğinde yeni adresle C2’yi açıp connect komutunu tekrarla.

## Toplu Android kurulumu

`theta add android --all` yalnızca adb tarafından yetkilendirilmiş USB cihazlarını sırayla işler. Belirli cihazlarda `theta add android --serial SERI_A --serial SERI_B` kullan. Her telefon için ayrı davet oluşturulur. Yukarıdaki parmak izi kontrolünü her telefonda tekrarla. Bir cihaz başarısız olursa diğerleriyle devam edilir ve komut sonunda başarısız seri numaraları gösterilir.

## Güncelleme

Önce `theta backup` çalıştır. Elle açılan C2’yi durdur. Kullanıcı servisi etkinse güncelleme onu yeniden başlatır. Güvendiğin kaynaktan aldığın paket ve SHA-256 değeriyle çalıştır.

```sh
theta update /yol/Theta-Linux-x86_64.tar.gz --sha256 "$SHA256"
theta nodes
```

`theta update` parametresiz çalışırsa GitHub main dalını indirip derler. Git, Rust 1.88, CMake, C/C++ araçları, OpenSSL geliştirme dosyaları, pkg-config, strip, Node ve npm gerekir. Yeni paket APK içermiyorsa mevcut APK korunur. `theta update --rollback` önceki uygulama sürümüne döner. Veritabanını veya uzak worker sürümlerini değiştirmez.

## Yedek ve geri yükleme

`theta backup` yerel Compose PostgreSQL verisini, CA dosyasını, yerel worker kimliğini, operatör anahtarını, PostgreSQL parolasını ve sunucu IP’sini var/backups içine kaydeder. Arşiv şifrelenmez. Yalnızca güvenilir ve korumalı depoda sakla. Harici veritabanı, etcd, modeller ve diğer cihazların özel anahtarları kapsam dışıdır. `theta backup enable` her gün yerel saatle 03.00’te çalışır. PostgreSQL açık kalmalı. `theta backup disable` zamanlayıcıyı kapatır. Eski yedekler otomatik silinmez.

Aynı küme ve PostgreSQL parolasıyla, yalnızca güvendiğin bir arşivi kullan. Özet kontrolü dosya bozulmasını algılar. Arşivin kaynağını doğrulamaz. C2’yi durdur, Docker bağımlılıklarını açık tut. Aşağıdaki örnek systemd kurulumu içindir.

```sh
theta restore /yol/yedek.tar.gz
systemctl --user stop theta.service
theta restore /yol/yedek.tar.gz --apply
systemctl --user start theta.service
theta nodes
```

Uygulama öncesi mevcut durum yedeklenir. Geri yükleme üyelikleri de eski tarihe döndürür. Yedekten sonra iptal ettiğin cihazların durumunu tekrar kontrol et.
