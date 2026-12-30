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
- Sunucuya doğru yalnızca güvenilen LAN üzerinde TCP 18443 (eşleştirme), TCP 18444 (üyelik) ve TCP 19444 (merkez worker) erişimi gerekir. Panel, veritabanı ve etcd yerel kalır.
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

Telefonda sunucu adresini kontrol et ve **Katıl** seçeneğine dokun. Terminal ve telefondaki CSR SHA256 değerlerinin tamamı aynıysa terminalde `e` ile onayla. Bellek sınırı ile şarj ayarını kontrol edip **Başlat** seçeneğine dokun. USB kablosu çıktıktan sonra da çalışması için cihaz şarjda kalmalı veya yalnızca şarjdayken çalıştırma ayarı kapalı olmalı. İşin bitince USB hata ayıklamasını kapatabilirsin.

Uygulama kuruluysa kablosuz eşleştirme için `./theta add android` çalıştır. Geniş bir terminal kullan, yazıyı küçültüp QR kodunun tamamını göster. Telefonda **QR ile eşleştir** seç. Aynı parmak izi kontrolünü yap. Davet tek kullanımlık ve 120 saniye geçerlidir. Ekran görüntüsünü paylaşma. Eşleşmiş cihazın tekrar çalışması için yalnızca **Başlat** yeterli.

## Kapsam

Bu paket worker yönetimini ve dağıtık hesaplama testlerini kurar. C6 yerel model API’si için --model seçeneği gerekir. Bağlanan worker’lara GGUF işi otomatik atanmaz.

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

## GPU

Worker açılışında `auto` önce CUDA 0, sonra Vulkan 0 ve son olarak GGML CPU dener. Açılış kontrolü altı küçük hesabı gerçek cihazda çalıştırır. Seçimi zorlamak için aşağıdaki komutlardan uygun olanı kullan. Açıkça seçilmiş GPU başarısız olursa işlem hata verir. `auto` desteklenmeyen veya hatalı cihazda CPU ile çalışabilir. Bu sıra bir hız ölçümü içermez.

```sh
./theta doctor --backend cuda:0
./theta doctor --backend vulkan:0
./theta up --backend cuda:0
./theta add pc mehmet@192.168.1.21 --backend vulkan:0 --autostart
```

Sunucuyu başlatırken tek bir `up` komutu kullan. CPU için `--backend cpu`, başka bir GPU için `--backend vulkan:1` gibi bir dizin seç. Servisli kurulumda `./theta install --autostart --backend cuda:0` kullanılabilir. GPU başlatma sonucu `theta nodes` içindeki backends alanında görünür. Android'de Worker ekranında Oto, Vulkan veya CPU seç. Desteklenen fiziksel GPU ve sürücü gerekir. Yazılımsal Vulkan adaptörleri kullanılmaz.

### Yerel model API’si

Bu sürümde model yükleyici yalnız sabit Stories260K GGUF dosyasını kabul eder. Model pakete dahil değildir. OpenSSL komut satırı aracı gerekir. Depodaki benchmarks/inference/c1/check.sh betiği model dosyasını ve referans uygulamayı hazırlar.

```sh
./theta up --model /yol/model.gguf --backend cuda:0
```

Android seçilmediyse iki yerel hesaplama süreci başlar. Her ikisi de aynı GPU'yu seçebilir. Bu iki fiziksel cihaz anlamına gelmez. Yerel istemci API'si 127.0.0.1 üzerinde 18082 portunda çalışır. API anahtarı var/api-token dosyasındadır. Panel anahtarı ayrıdır. API anahtarını paylaşma. Bu anahtar yerel veritabanı yedeğine dahil değildir.

### Android ile deneysel model paylaşımı

Aşağıdaki örnekte IP adresini PC’nin LAN adresiyle, SERI_A değerini `adb devices` çıktısındaki yetkilendirilmiş ARM64 telefonla değiştir. Cihazlarda aynı güvenilir yerel ağ ve açık USB hata ayıklama gerekir. Komut kişisel verileri içerebilecek istem tokenlarını seçilen cihazlara gönderir. Yalnızca güvendiğin cihazları kullan.

```sh
./theta up 192.168.1.20 --model /yol/model.gguf --backend cuda:0 --android SERI_A --android-backend vulkan
```

En fazla üç telefon için `--android` seçeneğini tekrarla. Bu deney APK'dan bağımsızdır. ADB, her telefonun geçici dizinine ARM64 hesaplama programını, planı, o telefona ait ağırlık parçalarını ve deney kimliğini taşır. Süreç başlatma ve istek girdileri USB üzerinden gider. Süreçler arası tensorlar ve token onayları mTLS korumalı TCP ile LAN üzerinden taşınır. PC’deki dinamik TCP portunun telefonlardan erişilebilir olması gerekir. USB'yi çalışma boyunca bağlı tut. Normal kapanışta dosyalar silinir. Kablo koparsa terminalde bildirilen geçici dizini kontrol et.

APK ile katılan worker’lar matris, Reduce ve All-Reduce görevlerini alır. Panelden kayıtlı telefonların tamamı otomatik olarak model grubuna girmez. Android GPU’nun fiziksel kabulü bekliyor.

Kaynak koddan ARM64 programını üretmek için NDK ve aarch64-linux-android hedefi kurulu ortamda `apps/mobile/build-arm64.sh` çalıştır. Linux paketini oluştururken `THETA_ANDROID_RANK` değerini Cargo hedef dizini altındaki aarch64-linux-android/release/examples/c5 dosyasına ayarla. APK için `THETA_APK` kullan. Android programı içermeyen kaynak güncellemelerinde bu deney kullanılamaz.

## Theta model motoru

```sh
./theta model inspect model.gguf
./theta model quantize model.gguf compact.gguf Q4_K_M
./theta model run compact.gguf --ranks 3 --repeat 2 --tokens 24
./theta model run compact.gguf --ranks 3 --hybrid --backends cuda:0,vulkan:0,cpu
./theta up --model compact.gguf --parallel pipeline
```

`--ranks 3` aynı bilgisayarda üç süreç açar. Android için debug APK’da worker’ı başlat. İlk dağıtımda yetkili USB üzerinden `./theta model run compact.gguf --hub PC_IP --android SERI --apk --backends cpu,vulkan --repeat 2` kullan. Her ek Android için bir `--android` ve bir backend ekle. Cihaz eşleştirmek tek başına model aktarmıyor. Android’de servis durunca model kapanır.

`model serve` ve `up --parallel pipeline` yerel API’yi 127.0.0.1 üzerinde açar. Anahtar veri dizinindeki `api-token` dosyasındadır. Model adı dosyanın uzantısız adıdır. Bu mod düz metin ve greedy üretim içindir. Streaming, araç çağrıları ve modele özel sohbet şablonları henüz desteklenmez. Varsayılan `up --model` yolu eski Stories260K tensor akışıdır.

Üç veya dört aşamada ara aktivasyonlar doğrudan aktarılır. Wi-Fi cihazları birbirine erişemiyorsa `--relay` kullan. `--apk` için paketteki sürümle uyumlu worker gerekir. `model run` için `--also "ikinci istem"` ve `--speculate`, `model serve` için `--continuous` seçenekleri vardır. Spekülatif doğrulama ve sürekli gruplama iki veya dört yuvalı pipeline ile çalışır. Spekülatif doğrulama bir sonraki taslak tokenı sınar.

### USB üzerinden PC ve Android

Linux PC ve tek Android için USB internet paylaşımı zaten açıksa güncel stage ikilileriyle şu komut kullanılabilir.

```sh
./theta model run tinyllama.gguf --android SERI --usb-tether --tensor \
  --tensor-sync ffn --activation auto --backends vulkan,vulkan
```

`--usb-tether` telefon ayarlarını değiştirmez. Android'de rndis, usb veya ncm ve PC'de rndis_host, cdc_ncm veya cdc_ether aranır. Her telefon için benzersiz bir eşleşme ve her iki yönde doğrudan rota gerekir. [Çoklu telefon, aktarıcı ve kurtarma](tcp-usb.md) seçenekleri de kullanılabilir. TCP seçilen IP adreslerine bağlanır. Doğrulama başarısızsa işlem durur. ADB kurulum ve süreç yönetimi için kullanılmaya devam eder.

### Toplama ve aktarım seçenekleri

- `--tensor-sync auto` varsayılandır. Yüzde belirtilmemişse ve iki bellek bütçesi yeterliyse her iki rank tüm attention hesabını yapar ve tüm KV geçmişini tutar. Yalnız FFN katkıları paylaşılır. Aksi halde attention da bölünür.
- `--tensor-sync ffn` yerel attention gerektirir. TinyLlama için konum başına 22 toplama yapılır. `--tensor-percent` bu kipte yalnız FFN payını belirler. `--tensor-sync full` klasik 44 toplamayı korur. Farklı GPU'larda yerel attention sonuçları yuvarlama nedeniyle ayrışabilir. Seçilen planı `profile[].replicated_attention` gösterir.
- `--tensor --tensor-sync head --activation fp32 --window 1` tüm decoder katmanlarını ve KV önbelleğini ilk cihazda tutar. İki GPU son aktivasyondan kendi sözlük satırlarının en yüksek skorunu paralel hesaplar. `head_cut` ilk cihaza ayrılan satır sayısıdır. Varsayılan pay cihaz profilleri ve bellek bütçesinden gelir. `--tensor-percent 90` ilk cihaza satırların yaklaşık %90’ını verir. Her parça en az iki satır gerektirir. Bu kip iki güncel bağımsız worker kullanır, tek satırla çalışır ve spekülatif üretimi desteklemez.
- `--tensor-sync layers` katmanları iki ardışık gruba ayırır. Tek dizinin gecikmesini azaltmak için tahmini toplam işlem süresini en aza indiren, her iki cihaza da sığan bir kesim seçer. Çıktıda `layers` sınırları gösterir. Örneğin `[0, 21, 22]` ilk 21 katmanı PC'ye ve son katmanı telefona verir. Katman içi toplama yoktur.
- `--tensor-sync adaptive` yerel attention ve FFN paylaşımını katman gruplarıyla karşılaştırır. İki seçenek de `--tensor` gerektirir ve elle belirtilen pay, sözlük bölme veya parçalı toplama seçenekleriyle birlikte kullanılamaz. Katman grubu seçildiğinde worker'lar pipeline kipine geçer. Plan oturum açılırken seçilir.
- `--activation fp32` varsayılandır. Tensor ve pipeline için `auto` blok başına %0,5 göreli L2 hata sınırıyla INT8, FP16, BF16 veya FP32 seçer. `int8`, `fp16` ve `bf16` tek bir sıkıştırma biçimini dener. Temsil edilemeyen blok FP32 kalır. Sıkıştırma ek kopya ve hesaplama gerektirir, token seçimini değiştirebilir. `profile[].activation_tx.bytes` gönderilen yükü, `fp32_bytes` aynı verinin FP32 boyutunu verir. Ağ başlıkları hariçtir.

### İki Android cihazla tensor paralelliği

İki ARM64 Android cihazı aynı yerel ağa bağla. İkisinde de ADB erişimini doğrula. Kaynaktan çalıştırırken önce `apps/mobile/build-arm64.sh` ile güncel ARM64 stage ikilisini derle. Linux paketinde aynı sürümün `bin/android/stage` dosyası bulunmalıdır.

```sh
./theta model run tinyllama.gguf --tensor --android-only \
  --android TELEFON_SERI --android TABLET_SERI --hub TELEFON_WIFI_IP \
  --backends vulkan,vulkan --memory 512,512 --context 128 --tokens 100 \
  --prompt "Once upon a time"
```

Bu komut geçici ADB süreçleri kullanır. `--hub` ilk Android cihazın yerel IPv4 adresidir. PC planı ve model dilimlerini hazırlar, token kimliklerini metne dönüştürür. İlk cihaz çıktı projeksiyonunu ve token seçimini yapar. Girdi tablosu ve katman normalizasyonları iki cihazda da tutulur. Yerel attention ile FFN paylaşımı cihaz profillerine göre seçilir. Eşit pay için uygun modellerde `--tensor-sync ffn --tensor-percent 50` kullan. Toplama sayısı attention dağılımına bağlıdır. Çıkış projeksiyonu ve FFN down dilimlerinin kuantizasyon bloklarına hizalanması gerekir.

`--tensor` iki bağımsız süreç gerektirir. `--hybrid` ve `--apk` ile birlikte kullanılamaz. `--memory` sınırını her cihazın kullanılabilir belleğine göre seç. `--tokens` üst sınırdır, EOS daha erken durdurabilir. `all_reduce` her süreçte aynı mantıksal işlemleri sayar. İki sayacı birbirine ekleme.

İlk cihaza %75, ikinciye %25 pay vermek için komuta `--tensor-percent 75` ekle. KV başlıkları tam sayıya bölünmelidir. Planlayıcı FFN bloklarını katmanlar arasında dengeleyerek toplam payı korur. Örneğin 22 katmanlı TinyLlama’da 256 kanallı bloklarla ilk cihaz sırayla 4.096 ve 4.352 kanal alır. Bu oran paylaşılan matrisler içindir. Çalışma süresi ve toplam bellek oranları farklı olabilir.

### CPU ve Vulkan ile asenkron yürütme

`model run` ve `model serve` varsayılan olarak `--window 2` kullanır. `--window 4` tek bir GPU penceresine en fazla dört satır yerleştirir. Tek dizinin henüz üretilmemiş tokenları birbirini bekler.

Dört iş için tüm ranklar `dag_window: 4` bildirmelidir. Tek rank, iki ranklı tensor veya pipeline ve doğrudan bağlı üç ya da dört ranklı pipeline desteklenir. Eski worker, hibrit plan veya üç ve üzeri ranklı merkez aktarmasıyla dört iş seçilirse denetleyici isteği göndermeden hata verir. İki iş seçildiğinde bu gruplar sıralı çalışır. Konum izi için `--window 1` kullan.

Rank profilinde `peak_lanes` aynı anda yürütülmek üzere kuyruğa alınan veya sonucu beklenen en yüksek iş sayısıdır. Bir ara rank girdileri sırayla aldığında bu değer pencere genişliğinden küçük olabilir. `cpu_jobs` CPU kuyruğunda tamamlanan görevleri, `scheduled` projeksiyonları, `deferred` asenkron Vulkan projeksiyonlarını sayar. `gpu_wait_ns` sonuç beklemelerinin toplamıdır. Aynı zaman aralığı birden çok işte sayılabildiği için bu sayaçları toplayarak toplam istek süresi hesaplama.

### Bağımsız Vulkan pipeline pencereleri

`--pipeline-depth` aynı turdaki bağımsız pencere sayısını 1–4 arasında sınırlar. Uyumlu Vulkan pipeline grubunda varsayılan 4'tür. Sabit birden fazla istekle çalışan Vulkan `layers` ve katman gruplarına geçen `adaptive` kiplerinde varsayılan derinlik iki dizi başına bir pencere olacak şekilde en fazla dört seçilir. Dört dizide `--window 4 --pipeline-depth 2` iki çift oluşturur. `aggregate_tps` tüm dizilerin toplam üretimidir. Tek dizinin üretim hızını karşılaştırırken tek istekle `decode_tps` kullan. `--pipeline-depth 1` tek pencereye döner. `--window 2 --pipeline-depth 3` ile altı, `--window 4 --pipeline-depth 4` ile en fazla 16 bağımsız dizi aynı tura girebilir. Ortak bağlam bütçesi geçerlidir. Az sayıda dizi varsa pencere başına satır sayısı azalır. Derinliği düşürmek daha fazla satırı tek GPU gönderiminde toplayabilir.

İki rank veya doğrudan bağlı üç ya da dört rank gerekir. Tüm ranklar istenen genişliği `pipeline_rows` ile bildirmelidir. Eski worker, tensor, hibrit, taslak doğrulama, tek satırlık pencere veya termal kısıt durumunda tek pencere kullanılır. Aynı dizinin ardışık prefill konumları birden çok pencereye dağıtılmaz. Açıkça seçilen `--prefill-chunk` korunur.

`profile[].pipeline` içinde `depth` grup için seçilen sınırı, `rounds` birden fazla pencere kullanılan tur sayısını, `peak_windows` aynı anda başlatılmış ve henüz tamamlanmamış en yüksek pencere sayısını verir. `peak_phases` çok pencereli turlarda aynı anda zamanlanmış veya bekleyen aşamaların en yüksek sayısıdır. Sayaçlar donanımın eşzamanlı çalıştığı süreyi ölçmez.

### Sayfalı KV ve toplu Vulkan hesaplaması

`--window 2` veya `--window 4` seçildiğinde uyumlu Vulkan projeksiyonları otomatik olarak birleştirilir. Birleşik veya ayrı paketli Q/K/V için pencerenin tamamında bağımsız diziler, 64 veya 128 elemanlı başlıklar, en fazla 2048 konumlu bağlam ve tek GPU tamponuna sığan yerel KV gerekir. Her satır kendi konumuna kadar okur. Aynı dizinin art arda gelen konumlarında FFN yine toplu çalışabilir. Girdi ya da ara sonuç toplamı 65.536 FP32 eleman sınırını aşan projeksiyonlar tek tek çalışır.

Rank profilindeki `gpu_attention_batches` ve `gpu_ffn_batches` toplu gönderimleri, `gpu_attention_rows` ve `gpu_ffn_rows` bu gönderimlerdeki satırları sayar. `kv_host_pages` ve `kv_gpu_pages` içindeki `live` istek sonundaki aktif sayfa sayısıdır. `peak_live_bytes` oturum boyunca kullanılan en yüksek aktif KV yükünü gösterir. Boş havuz, sayfa tablosu, sürücü ve diğer tamponlar bu sayıya dahil değildir. `alloc_ns` uygulamanın sayfa edinme süresidir.

### Vulkan ile doğrudan GPU toplaması

`--tensor` ile iki rank kullanıldığında desteklenen Vulkan projeksiyonları GPU'da toplanır. Eşlenebilir tamponlar ve yeterli bellek varsa ayrıca seçenek vermek gerekmez. Uzak katkı doğrulandıktan sonra GPU iki katkıyı toplar ve residual değerini bir kez ekler. Tek satırlı yerel attention yolunda residual bir sonraki normalizasyona kadar GPU'da kalır. `tensor_chain` donanım ve model uygunluğunu, `profile[].tensor_resident_layers` gerçekleşen katman sayısını gösterir. Birden fazla satır birlikte işlendiğinde veya uyumsuz bir modelde eski projeksiyon yolu kullanılır. `cpu_jobs` yalnız DAG'ın CPU kuyruğundaki görevleri sayar. Sıfır olması ağ ve kontrol işlerinin CPU kullanmadığı anlamına gelmez.

`profile[].gpu_reductions` GPU'da tamamlanan toplama sayısıdır. `gpu_ahb_reductions` Android donanım tamponu kullananları sayar. Her projeksiyon uygun olduğunda `gpu_reductions` ve `all_reduce` eşit olur. `--reduce-block` veya `--trace-position` seçildiğinde CPU toplaması korunur.

### Parçalı toplama ve token seçimi

İki ranklı `--tensor` grubunda aşağıdaki seçenekler ayrı ayrı veya birlikte kullanılabilir. Her iki worker da güncel olmalıdır. Varsayılan seçim rank 0 üzerindeki tam çıktı başlığıyla yapılır.

- `--reduce-block 512` gelen FP32 katkılarını 512 baytlık bloklar halinde toplar. Diğer boyutlar 1024, 2048, 4096 ve 8192 bayttır. Son blok kısa olabilir. Akış tamamlanıncaya kadar residual değişmez.
- `--vocab-shards rank0` her ranka sözlüğün yarısını verir. Giriş embedding'i her iki rankta tamdır. Bağlı ağırlıklarda yerel çıktı satırları ek bellek kullanır.
- `--vocab-shards pc` aynı adayları Python denetleyicisine gönderir. Rank 0 seçimi doğrular. Greedy seçiminde eşit skorda küçük global token kimliği kazanır.

`--prefill-chunk 1` her turda dizi başına en fazla bir giriş konumu işler. Sınır 1 ile pencere genişliği arasında seçilebilir. Bu seçenek için pencere 2 veya 4 olmalıdır. Hibrit mod ve spekülatif doğrulama kapalı olmalıdır.

`model serve --continuous` güncel worker grubunda tamamlanan kısa yanıtı uzun isteği beklemeden teslim eder. Biten dizinin KV kapasitesi aynı grup çağrısında tekrar kullanılabilir. Tek grup çağrısında en fazla 32 dizi kabul edilir.

### Vulkan üzerinde kalıcı aktivasyonlar

Uygun paketlenmiş Vulkan katmanlarında Theta, her bağımsız satırı bir kez yükler. RMSNorm, attention, ilk residual toplamı, RMSNorm, FFN ve ikinci residual toplamı aynı komut tamponunda çalışır. Yerel katmanlar arasında aktivasyon CPU'ya dönmez. Pipeline sınırında sonuç giriş satırlarının belleğine geri yazılır. Tek GPU'da tüm satırlar token bekliyorsa ve tek parçalı çıktı ağırlıkları ile logitler tamponlara sığıyorsa son RMSNorm ve token seçimi de GPU'da çalışır. CPU'ya satır başına yalnızca kimlik ve skor döner.

DAG zamanlayıcısı bu zinciri tek bir GPU işi olarak gönderir. Q ve K matrisleri Q4_K, V matrisi Q6_K olduğunda üç matrisin her biri tek yuvaya sığıyorsa özgün biçimleri korunur. Birleşik ve ayrı QKV kullanan katmanlar aynı pencerede çalışabilir. `profile[].dag_resident_nodes` bu yolda tamamlanan pencere sayısını verir. İki ranklı pipeline içinde rank 0 bir satırın dönüşünü beklerken sonraki satırı gönderebilir.

Bu yol otomatik seçilir. Bu yerel zincir aynı dizinin ardışık konumlarında, hibrit kipte ve konum izinde kullanılmaz. Tensor kipinde tek satır için yukarıdaki ayrı toplama yolu çalışabilir. `profile[].gpu_resident_layers` bu yoldaki satır ve katman çiftlerini, `gpu_resident_readbacks` yerel katman zincirinin sonundaki geri okumaları, `gpu_resident_tokens` aynı zincirde seçilen tokenları sayar. Diğer yollardaki GPU işlemleri bu üç sayaca dahil değildir.

### Paylaşımlı Vulkan tamponları

Vulkan sürücüsü `MAPPABLE_PRIMARY_BUFFERS` desteklediğinde, kalıcı aktivasyon yolu dört yuvalı bir havuz kullanır. Her yuva bir pencereyi taşır. Bir pencere en fazla dört bağımsız satır içerir. Bu sayılar ayrı sınırları gösterir. Zamanlayıcı, token ve KV bağımlılıklarını korur.

İlk rank giriş vektörlerini doğrudan eşlenen belleğe açar. Sonraki ranklar `receive_into()` ile aynı tamponu doldurur. Tüm parçalar ve akış sonu doğrulanınca CPU eşlemesi kapatılır. GPU işi tamamlandıktan sonra gönderici, çıktıyı ayrı bir CPU vektörüne kopyalamadan okur. Son gönderim ve yeniden iletim referansı bırakılana kadar yuva yeniden verilmez. Havuz, dört yuvanın tümü için bellek bütçesi gerektirir. Eşleme desteği yoksa aktarım için mevcut kopyalı yol kullanılır.

`profile[].gpu_shared_slots` sırasıyla dört yuvanın kaç defa ayrıldığını gösterir. `gpu_shared_rx` ve `gpu_shared_tx`, doğrudan eşlenmiş tamponlardan geçen aktivasyon satırlarını sayar. İlk rankın son token seçimi için CPU'ya aldığı satırlar bu sayaçlara girmez. TCP ve işletim sistemi ağ tamponları ayrı kalır. Bu özellik RDMA sağlamaz.

### Android donanım tamponları ve TCP

Android'de dört yuva için önce `AHardwareBuffer` BLOB içe aktarımı denenir. Sürücü Vulkan 1.1, Android harici bellek uzantısı, CPU erişimli GPU veri tamponu ve tutarlı, CPU'ya eşlenebilir bir bellek türü sağlamalıdır. İşletim sisteminde `AHardwareBuffer_isSupported` bulunmalı ve istenen kullanım birleşimini kabul etmelidir. Dört içe aktarımdan biri başarısız olursa havuz standart Vulkan tamponlarına döner. Donanım tamponu stage işlemi içinde kalır. GPU yazımlarını CPU'ya görünür kılan bariyer ve GPU tamamlanma bildirimi okumadan önce uygulanır. [Vulkan bellek kuralları](https://docs.vulkan.org/spec/latest/chapters/memory.html#memory-external-android-hardware-buffer)

Little-endian cihazlarda eşlenen pipeline çıktısının sahibi `Bytes` nesnesine aktarılır. Satırlar ve bloklar aynı belleğe referans verir. TLS yazımı tamamlanıp son referans bırakıldığında yuva serbest kalır. Dört yuva doluysa stage boş yuva için en fazla 30 saniye bekler. İleti başlıkları, parça boyutları ve alıcı doğrulaması değişmez. Bu yol şifreleme ve ağ yığını içindeki kopyaları kapsamaz.

- `profile[].gpu_ahb_windows` Android donanım tamponu kullanan pencere sayısıdır. Standart Vulkan yolunda sıfırdır.
- `profile[].tcp_owned_tx` sahipliği taşıma katmanına aktarılan aktivasyon satırlarını sayar. Tek cihazda ranklar arası gönderim yoksa sıfırdır.

Gerçek cihaz testi için `THETA_STAGE_BIN`, `THETA_ARM_STAGE`, `THETA_AHB_SERIAL` ve `THETA_AHB_HUB` değişkenlerini yerel olarak tanımla. Son değer PC'nin LAN IPv4 adresidir. `PYTHONPATH=tests python3 -m unittest test_native_model.Native.test_android_hardware_buffer_pipeline` sabit yerleşimli küçük bir modelle çalışır. AHB yerine standart Vulkan kullanılırsa test bunu bildirir.

### Bağımsız hesaplama grupları

Varsayılan tek gruptur. `--groups 2`, `3` veya `4` her grup için modelin ayrı bir kopyasını yükler. Her kopya kendi grubunun belleğine sığmalıdır. Aşağıdaki örnekte ilk istek PC'ye, ikincisi telefona gider.

```sh
./theta model run tinyllama.gguf --groups 2 --android TELEFON_SERI \
  --backends vulkan:0,vulkan:0 --memory 2048,2048 --prompt "Merhaba" --also "Hello"
```

`--ranks` yerel süreçlerin toplam sayısıdır. Önce yerel süreçler, ardından `--android` sırasındaki telefonlar gruplara dönüşümlü dağıtılır. `--memory` (MiB), `--backends` ve profil girdileri bu dağıtımdan önceki sırayı izler. Tek başına grup yöneten telefon ADB kabuğunu kullanır. `--apk` ile her grubun yöneticisi PC'de olmalıdır.

`model serve` aynı seçenekleri kabul eder. Yeni istek en az işi olan açık gruba gider. Eşitlikte sıra dönüşümlüdür. Yanıttaki `theta_group` sıfırdan başlayan grup numarasıdır. API anahtarıyla `GET /v1/groups` kuyrukları, epoch değerlerini ve bayt cinsinden kotaları gösterir. `DELETE /v1/groups/0` yalnızca ilk grubu kapatır ve o grubun bekleyen ve çalışan isteklerini iptal eder. Yarım kalan istekler başka grupta otomatik tekrar edilmez.

### Termal adaptasyon

`model run` ve `model serve` için `--thermal off` varsayılandır ve sensörler okunmaz. `--thermal auto` uyarlamayı etkinleştirir. `--thermal observe` yalnızca gözlem ve karar kaydı üretir. Eski worker içeren gruplar istenen pencereyi korur.

Bir rank kalıcı ısınma bildirirse denetleyici **sonraki istek** için tüm ranklarda pencereyi 4'ten 2'ye veya 2'den 1'e indirir. Zaten tek yuvalı plan değişmez. Pencere 1 olduğunda yeni canlı kabul, taslak doğrulama ve çok konumlu prefill o istekte devre dışıdır. Diğer durumlarda prefill sınırı etkin pencereyi geçmez. Tüm ranklar toparlandığında istenen genişlik geri gelir. Tek seferlik bir çalıştırma sonraki istek olmadan yeni pencereye geçmez.

Üst düzey `thermal` alanında `requested`, `effective`, kararı veren `limited_ranks`, sıradaki karar için `next_limited_ranks` ve karar süresi `decision_ns` bulunur. `decode_quarters` ana dizide ilk token sonrasındaki aralıkların ilk ve son çeyreğini karşılaştırır. Dört aralıktan kısa yanıtta değer boştur. Bu süreler eşzamanlı diğer işlerin beklemesini içerebilir.

Rank başına `profile[].thermal` içindeki `first` ve `last` sensör örnekleridir. `gpu_mc` ve `battery_mc` milisantigrat derece, `gpu_hz` hertz cinsindendir. `missing` okunamayan alanları belirtir. `first_quarter_ns` ve `last_quarter_ns` yerel hesap ve GPU bekleme sayaçlarının konum başına ortalamasıdır. Aktarım ve token onayı bu karara dahil edilmez. Linux üzerinde tek bir AMD GPU sensör dizini bulunursa `amdgpu` okunur. Android uygulaması özel bir dosyadan sistem durumunu ve batarya verilerini, bağımsız Android stage ise yerel sistem servislerinden erişebildiği bilgileri alır.

## Asenkron GPU profili ve donanım kalibrasyonu

`./theta model run` komutunda `--profile-position N` ilk dizinin sıfırdan başlayan N konumunu içeren pencereyi izler. DAG, kalıcı decoder, tensor zinciri ve GPU toplaması etkin kalır. Sonuç her rankın `operator_profile` alanındadır. `--trace-position` seri kritik yol incelemesi içindir. İki izleme seçeneğinden birini kullan.

- `--cost-table /tmp/theta-costs.sqlite` yerel tabloyu açar. İzleme açıksa başarılı isteğin ölçümleri aynı işlemde yazılır. İzleme kapalıyken tablo yalnızca yerleşim kararına veri sağlar. Elle verilen `--profile` ile birlikte kullanılmaz.
- `--cost-phase decode --cost-context 128 --cost-rows 1` yerleşim için hedef iş yükünü seçer. Varsayılanlar decode, ayrılan bağlam ve tek satırdır. Prefill için `--cost-phase prefill` kullan. Kaydın fazı gerçek yürütmeden gelir.
- Tablo yeni grup kurulurken okunur. Çalışan grubun ağırlık dağılımı istek ortasında değişmez. `layer_costs`, `cost_sources` ve `stale_costs` alanları kullanılan ölçümleri ve sürüm uyuşmazlıklarını gösterir. Ölçüm dosyalarını depo dışında tut.

## AHTP ölçümleri

Depo kökünde NDK ve Rust Android hedefi ayarlandıktan sonra iki örneği üret. CUDA veya Vulkan destekli yerel bilgisayar gerekmez. ADB cihazları yetkilendirilmiş olmalı. Ham JSONL dosyalarını depo dışında tut.

```bash
cargo build --locked --release -p infer-inference --target aarch64-linux-android --example stage --example ahtp_net
cargo build --locked --release -p infer-inference --example ahtp_net
./theta model run tinyllama.gguf --android-only --android TELEFON_SERI \
  --context 128 --tokens 100 --window 1 --backends vulkan --memory 1536 --trace-position 5
python3 -m benchmarks.inference.ahtp tinyllama.gguf TELEFON_SERI TABLET_SERI \
  --hub TELEFON_WIFI_IP --repeat 5 --tokens 100 > /tmp/theta-rows.jsonl
python3 -m benchmarks.inference.ahtp_path /tmp/theta-rows.jsonl
python3 -m benchmarks.inference.ahtp_net --samples 10
python3 -m benchmarks.inference.ahtp_net --samples 10 --android TELEFON_SERI TABLET_SERI --hub TELEFON_WIFI_IP
```

Tek telefon için LAN adresi gerekmez. İkinci komut grubunda telefon, tablet, pipeline ve iki tensor dağılımı denenir. Sırayı değiştirmek için örneğin `--cases tablet tp50 phone pipeline tp75` ekle. Her grupta ısınma dışarıda kalır, tekrarlar sırayla izsiz ve izli çalışır. Referans ilk grubun ısınma çıktısıdır. Model özeti, gerçek çıktı sayısı ve tokenlar eşleşmeden hız kıyaslama. Kısa koşularda p95 ve p99 en büyük aralığa denk gelebilir. `--cases independent --repeat 4` dört bağımsız isteği önce tek telefonla, sonra iki ayrı model kopyasıyla işler. Bu deneyde her iki cihaz da tam modeli taşıyabilmeli. Toplam hız ilk görevden son tamamlanmaya kadar ölçülür.

`--tensor --tensor-percent 75 --ffn-blocks 19` ilk rank için attention payını %75'te tutar ve FFN down matrisinin sütunlarını her katmanda 19 tam blok olarak ayırır. Gate ve up satırları bu aralığı izler. TinyLlama Q4_K_M için diğer rank'a üç blok kalır. Blok sayısı verilmezse eski yüzdelik dağılım korunur.

**İzi okuma**

- `--trace-position` tek dizide sıfırdan başlayan bir giriş konumudur. Pencere 1 olmalı. Tek rank, iki rank pipeline ve iki rank tensor desteklenir. Beş giriş tokenında konum 4 ilk çıktıyı, 5 ikinci çıktıyı seçer. Erken EOS nedeniyle erişilmeyen konumda olay olmaz. Kapasite 310 olay ve yaklaşık 68 kB'tır. `dropped` sıfırdan büyükse kritik yol aracı izi reddeder.
- `prefill_ns` ilk seçime kadar rank üzerinde geçen süreyi, `first_selection_ns` logits ve seçimi, `first_sync_ns` ilk uzlaşmayı ölçer. `stage_first_token_ns` ve `stage_decode_ns` rank 0 saatindedir. `ttft_s` ve `interval_s` PC'deki teslimi ölçer. Tek istek deneyinde API kuyruğu yoktur.
- GPU çağrıları üst operatörün içindedir. Vulkan'da `kernel_ns` desteklenen donanımda GPU zaman damgalarından hesaplanır. Desteksiz yolda null döner. `write_bytes` aktivasyon ve şekil yazımlarını, `readback_bytes` sonuç kopyasını sayar. Ağırlık yüklemesi ve ölçüm sorguları hariçtir. `wait_ns` CPU'nun submit sonrası eşleme beklemesidir. Bu süreler toplanmaz.
- `receive_offsets_ns` alım çağrısının başlangıcından uygulamanın ilk başlık baytını ve son veri baytını okumasına kadar geçen sürelerdir. `token_sync` ACK dahil uzlaşmayı kapsar. Ağ deneyi 104 B token turu, 1–32 KiB FP32 ping-pong, karşılıklı gönderim ve 44 ardışık değişim içerir. 8 KiB'da 1/3/5 ms gecikme ikinci rank'ta karşılıklı gönderim öncesinde veya ping yanıtı öncesinde uygulanır.
- Kritik yol aracı rank içi sıra ve karşılıklı gönderim bağımlılıklarını izler. İki rank aynı anda başlamış ve taşıma anlık kabul edilir. `service_ns` bu modeldeki en uzun işlem zinciridir. `residual_ns` rank 0 süresinden bu tahmin ve token uzlaşması çıkarılınca kalır. Başlama farkı, ağ, bekleme ve iz dışı işler sonucu etkileyebilir. Negatif fark model uyumsuzluğunu gösterir.

### Vulkan'da yerleşik attention ve greedy seçim

Stage, paketli Q/K/V ve çıktı matrisleri tekil GPU yuvalarına sığdığında, başlık boyutu 64 veya 128 ve dizi kapasitesi en fazla 2.048 konum olduğunda Vulkan attention yolunu otomatik kullanır. Üç matrisin kuantizasyon türleri farklı olabilir. Q/K/V, RoPE, causal GQA, softmax ve çıktı projeksiyonu aynı komut tamponunda çalışır. Dizi başına KV kapasitesi giriş uzunluğu ve çıktı sınırının toplamıdır. Dizi bırakılınca tamponlar da bırakılır. Taslak reddinde geri alınan konum bir sonraki yazımda yenilenir.

Bu yolda `gpu_attention_host` bir attention zincirini gösterir. Tek parçalı paketli sözcük projeksiyonunda `gpu_greedy_host` yalnızca seçilen kimliği geri okur. Eşit skorda küçük token kimliği seçilir. Parçalı sözcük tablosunda seçim host üzerinde devam eder. Desteklenmeyen attention şekillerinde ilk konumdan itibaren eski yol kullanılır. Aktif KV geçmişi hata durumunda sessizce değiştirilemez. Kalıcı zincir dışında RMSNorm CPU üzerinde çalışır. Uyumlu tensor projeksiyonlarında GPU toplaması residual işlemini de içerir.

Fiziksel Vulkan adaptöründe `cargo test --locked -p infer-vulkan --lib -- --ignored` komutu GQA, taslak geri alma ve eşit skorda seçim davranışını sınar.

### B3 ve B4 ile otomatik yerleşim

`model run` veya `model serve` komutuna `--optimize` ekleyin. Varsayılan davranış korunur. Tek cihaz, ardışık katmanlar, tam TP ve yerel attention ile bölünen FFN aynı profil üzerinden karşılaştırılır. `--tensor --tensor-sync full` ve `--tensor --tensor-sync ffn` ilgili modu zorunlu tutar. Elle sabitlenmiş kesimler, hibrit, ayrı sözlük ve bloklu toplama seçenekleriyle birlikte otomatik seçim kullanılamaz.

`--profile` her fiziksel rank için bir JSON nesnesi içeren liste okur. Örnekte yönlü bağlantının 2048 baytlık decode aktarımı için süreler nanosaniyedir.

```json
[
  {"ns": 400000, "route": "pc-1", "migration_ns": 90000000,
   "links": {"1": {"route": ["pc-1", "usb-1"], "decode": {"2048": {"encode": 500, "copy": 0, "wire": 65000, "decode": 600}}}}},
  {"ns": 550000, "route": "usb-1", "network_ns": 130000, "bytes_per_s": 300000000}
]
```

`ns` katman süresidir. `budget` ve `reserve_bytes` bayt cinsindendir. `embedding_ns`, `logits_ns`, `selection_ns` ek maliyetlerdir. Bir cihazı çıkarmak için `unavailable` değerini true yapın. Rota değişiminde `route` kimliğini yenileyin. Eşleşmeyen bağlantı gözlemi yerine yarım RTT ve bant genişliği tahmini kullanılır. Profili atomik dosya değişimiyle yenileyin. Alternatif olarak B2 operatör gözlemlerini `--cost-table` ile kullanın.

Başlangıçta `placement.candidates` maliyet ve bellek dökümünü verir. Her istekte `placement.action`, `generation`, `selected` ve `excluded` alanlarını inceleyin. `--placement-history DOSYA.sqlite` aynı iş yükünün karşılaştırılabilir decode gözlemlerini saklar. Tek plan varsa `regret_ns` ve `regret_pct` null kalır. Varsayılan geçiş maliyeti son grup hazırlama süresidir. Kazanç bu maliyeti geçmiyorsa geçerli yerleşim korunur.

Kopya adaylarını listelemek için depo kökünde `python3 scripts/audit_copies.py` çalıştırılabilir. Liste statik çağrı noktalarını içerir. Gerçek veri hareketi için operatör profilindeki `copy_bytes`, `host_copy_bytes`, `readback_bytes`, `write_bytes` ve eşleme sayaçlarını ayrı değerlendirin.
