# TCP ile USB üzerinden çıkarım

Amaç tek bir istekte doğrulanmış token üretim hızını en yüksek düzeye çıkarmaktır. Linux ve Android aynı protokol sürümünü kullanmalıdır. Eski ikililerle birlikte dağıtmayın. Sunucu yapılandırmasında `WORKER_TCP_ADDR` kullanılır. Android ModelStage iş sürümü 3’tür.

## Cihaz seçimi

ARM64 stage ve gerekiyorsa debug APK için [mobil derlemeyi](../apps/mobile/build-arm64.sh) kullanın. Telefonlarda USB internet paylaşımını etkinleştirin. Yetkili ADB bağlantısı kurulum ve süreç yönetiminde kullanılır. Modelin ranklar arasındaki trafiği seçilen IP bağlantısından geçer. Her tether için farklı adresler ve her iki yönde ağ geçidi olmadan doğrulanabilen rotalar gerekir. Belirsiz rotada Wi-Fi’a geçilmez.

```sh
./theta model run model.gguf --android SERI_A --usb-tether --backends cpu,vulkan:0
./theta model run model.gguf --android SERI_A --usb-tether --backends cpu,vulkan:0 \
  --pin-workers 0,1 --tensor --tensor-sync ffn --tensor-percent 50
./theta model run model.gguf --android SERI_A --android SERI_B --usb-tether \
  --backends cpu,vulkan:0,vulkan:0 --pin-workers 0,1,2 --tensor --tensor-sync ffn
```

USB modunda otomatik yerleşim varsayılandır. Sabit hibrit, sözlük ve head bölümleri kendi açık yerleşimlerini kullanır. PC varsa envanterde sıfırıncı sıradadır. Ardından telefonlar komut satırındaki sırayla gelir. `--pin-workers` listedeki cihazları verilen sırada zorunlu kılar. Katılan PC ilk rank olmalıdır. Tek cihaz daha uygun olduğunda otomatik seçim tek cihazla çalışabilir. `--tensor` verilirse tek cihaza düşülmez. Üç ve dört ranklı FFN toplamı FP32 kullanır. APK, bağımsız shell stage gerektiren tensor modunu desteklemez.

`--profile` ile cihaz başına ağ ve işlem maliyeti verilebilir. Ölçülmüş bağlantı verisi yoksa USB planlama varsayımları 500 µs gidiş dönüş ve 40 MB/s aktarım hızıdır. Bunlar performans sonucu değildir. Yerleşim kararı katman maliyetini, bellek bütçesini, aktarımı ve yeniden kurulum maliyetini hesaba katar. Geçiş sırasında iki neslin de belleğe sığması gerekir.

## İki telefon

```sh
./theta model run model.gguf --android SERI_A --android SERI_B --android-only \
  --usb-tether --pin-workers 0,1
./theta model run model.gguf --android SERI_A --android SERI_B --android-only \
  --usb-tether --pin-workers 0,1 --relay
```

İlk komutta telefonlar birbirine USB ağıyla bağlıdır. Denetleyicinin iki telefona da ADB erişimi gerekir. İkinci komutta iki telefon ayrı USB ağlarında Linux PC’ye bağlıdır. PC şifreli veriyi Linux `splice` ile aktarır. Modeli telefonlar yürütür.

ADB denetleyicisi olmadan tek istem için önceden oluşturulmuş ARM64 stage ile paket hazırlayın. Örnek adresleri gerçek tether IPv4 adresleriyle değiştirin.

```sh
./theta model run model.gguf --usb-tether --prepare-pair /tmp/theta-pair \
  --pair-ips 192.168.42.1,192.168.42.2 --prompt "Merhaba" --tokens 24
```

Her telefona yalnız kendi numaralı dizinini güvenli yoldan, özel ve çalıştırmaya izin veren bir konuma kopyalayın. Dizinler özel anahtar ve model parçaları içerir. Önce 0, ardından 30 saniye içinde 1 üzerinde `./run.sh` çalıştırın. Rank 0 token kimliklerini verir. Betik adres ve rotayı yeniden kontrol eder. Adres değişirse veya bir günlük sertifikalar sona ererse yeni paket oluşturun. İş bitince paketleri silin. Bu tek seferlik modda kopmadan sonra otomatik devam için canlı bir denetleyici bulunmaz.

## Oturum ve kurtarma

Her eş için kontrol ve veri iki kalıcı TCP_NODELAY bağlantısı kullanır. TLS 1.3, karşılıklı sertifika doğrulaması, ALPN, plan kimliği ve iki kanalın aynı oturuma bağlanması [protokolde](protocol/v1.md) tanımlanır. Yarım kalan mesaj, geçersiz sıra veya iptal oturumu geçersiz kılar. Bellek ve eşzamanlı yazım sınırları yereldir. Alıcı yavaşladığında TCP akış denetimi devreye girer.

Matris dilimleri sahiplerini TLS yazımı tamamlanana kadar tutar. FP32 toplamı alıcıda yeniden kullanılan tamponlarda yapılır. GPU erişimi için tamamlanma ve görünürlük ayrıca doğrulanır. TLS, çekirdek, sürücü ve biçim dönüşümlerindeki kopyalar tümüyle ortadan kalkmaz.

Denetleyici kopmada eski grubu kapatır, rotayı yeniden keşfeder ve yeni nesil açar. Üçüncü denemede uygun PC düzenlerinde erişilemeyen telefonlar elenir. Cihaz sabitlemeleri korunur. Son onaylı token dahil giriş öneki yeniden yürütülerek KV kurulur. Yalnız kalan tokenlar üretilir. Eski KV belleği yeni nesle taşınmaz. Sonraki istek sınırlarında elenmiş telefonlar en sık beş saniyede bir yeniden değerlendirilir. Geçiş başarısız olursa çalışan grup korunur. Kurtarılan istek için hız alanları boş bırakılır.

## Üç kabul ölçütü

Normal bir `model run` komutuna `--transport-record DERLEME_KIMLIGI` eklenirse son JSON satırı model özeti, cihazlar, rota, üretim ayarları ve sürümü içerir. Tek istek ve izleme kapalı olmalıdır. Model SHA-256 özeti üretimden sonra hesaplanır. Kayıt istem ve çıktı kimliklerini içerdiği için özel tutulmalıdır. Karşılaştırma aracı yalnız dosya okur. İlk dosya tek sonuç nesnesi, ikincisi referans nesnelerinin JSON listesidir.

```sh
python3 -m theta_model.transport_metrics mevcut.json referanslar.json
```

- Aynı model, hassasiyet, bağlam, giriş, token dizisi ve üretim ayarlarında her katılımcının tek cihaz kaydı gerekir. Dağıtık hız en hızlı katılımcıyı geçmelidir.
- Aynı cihaz ve rotadaki eski QUIC kaydının en az iki katı hedeflenir. Önceki çalışma ağacının taban kimliği tek başına referans sağlamaz.
- Hesaplamayla örtüşmeyen iletişim beklemelerinin birleşimi decode süresinin %10’undan az olmalıdır. `exposed_waits_ns` aynı saat alanında decode başlangıcına göre nanosaniye çiftleri alır. `profile[0].decode_transport` koordinatörün gözlemidir. Tek başına kritik yolun tamamını göstermez.

Eksik kanıt için ilgili sonuç `null` kalır. Yerel doğruluk testleri ve APK derlemesi fiziksel USB başarımını doğrulamaz.
