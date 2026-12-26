# Android worker

Linux x86_64 üzerinde Rust 1.88, Flutter 3.32.8, JDK 17, SDK 35, Build Tools 35 ve NDK 27.3.13750724 kullanıldı. ANDROID_HOME SDK dizinini göstermeli.

```bash
rustup target add aarch64-linux-android
apps/mobile/build-arm64.sh
cd apps/mobile
flutter analyze
flutter test
adb -s "$DEVICE" install -r build/app/outputs/flutter-apk/app-debug.apk
```

Yalnızca kendi ARM64 test cihazında debug paketi kullan. Farklı imzalı bir kurulum varsa kaldırma, aynı anahtarla tekrar derle. QR okut ve PC ile tüm CSR parmak izini karşılaştır. PC'de onayladıktan sonra Worker seç, Theta bellek bütçesini belirle, Başlat'a dokun. C2 gRPC portu 18444'tür. Anahtar Android Keystore içinde kalır. Yeniden eşleştirme yeni kimlik oluşturur. PC'den eski kimliği iptal et.

## Arka plan oturumu

Worker seçip Başlat’a dokununca Kotlin, Rust gRPC ve QUIC oturumunu aynı uygulama sürecinde bir Android foreground service içinde açar. Flutter görünümünün kapanması worker’ı durdurmaz. Ana ekrana dönmek, ekranı kilitlemek veya uygulamayı son kullanılanlardan kaldırmak için ek işlem gerekmez. Uygulamayı yeniden açtığında etkin oturum, şarj koşulu ve bellek sınırı geri yüklenir.

Android 13 ve üzerinde bildirim izni istenir. İzin verilirse bildirimdeki Durdur düğmesiyle katılım sonlandırılabilir. Uygulamadaki Durdur düğmesi izin verilmeden de çalışır. Yalnızca şarjdayken seçiliyse güç kesildiğinde servis kapanır. İş hazırlanırken ve yürütülürken işlemci için süreli uyanıklık kilidi kullanılır. İş bitince veya bağlantı kesilince kilit bırakılır.

İşletim sistemi güç ve ağ kısıtlamaları bağlantıyı geciktirebilir. Kullanıcı zorla durdurduğunda veya işletim sistemi süreci sonlandırdığında otomatik yeniden başlatma yoktur. Yeniden katılmak için Başlat’a dokun. Play dağıtımında [specialUse beyanı](https://developer.android.com/develop/background-work/services/fgs/service-types#special-use) incelenmelidir.

Fiziksel kabul bekliyor. Test cihazında ana ekran, ekran kilidi, son uygulamalardan kaldırma ve yeniden açma sırasında C2’de aynı worker oturumunun sürdüğünü kontrol et. Bildirimden durdurma, uygulamadan durdurma ve güç kesilmesi sonrasında bağlantının kapandığını ayrıca doğrula.

[CLI ile Android kurulumu](../../docs/quick-start.md) terminal QR veya USB üzerinden de yapılabilir.

## Theta bellek bütçesi

Worker ekranında kullanıcı tavanı en az 32 MiB'dir. Yeni kurulumda 128 MiB ile başlar. Başlatıldığında kip ve tavan kaydedilir. Otomatik kip kullanıcı tavanını ve fiziksel RAM'in dörtte birini aşmaz. Manuel kipte kullanıcı tavanı esas alınır. Her iki kipte de Android'in kullanılabilir bellek tahmininden düşük bellek eşiği ve güvenlik payı çıkarılır. Güvenlik payı 128 MiB ile toplam RAM'in 1/16'sından büyük olanıdır. Telemetri alınamazsa toplam kota 32 MiB ile sınırlanır.

Ekrandaki model ve worker değerleri ayrılan kotadır. Gerçek süreç RSS ölçümü için kullanılmaz. Model ağırlıkları, KV, çalışma alanı, TX/RX ve worker tensorları ortak tavana tabidir. Aktarım mesajı sınırları değişmez. Bütçe yetmezse model başlatma reddedilir. Bir rezervasyon çalışan süreç veya aktarım bitince iade edilir.

Android bellek baskısı bildirdiğinde yeni tahsisler durur. Geçici uyarıda 15 saniyelik bekleme uygulanır. Beş saniye aralıklı üç düşük bellek örneğinde servis kapanır. Aktif KV kayıtları başka bir isteğe verilmez.

`--apk` oturumlarında APK ile PC'deki `theta_model` paketini birlikte güncelle. Uygulama dizinindeki `cache/stages/active` kaydı `v2:<boş MiB>` biçimindedir. Eski oturum işaretleri ve sürümsüz biletler reddedilir. Geçici ADB stage süreçlerinin `--memory` ayarı bağımsızdır.
