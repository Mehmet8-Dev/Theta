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

Yalnızca kendi ARM64 test cihazında debug paketi kullan. Farklı imzalı bir kurulum varsa kaldırma, aynı anahtarla tekrar derle. QR okut ve PC ile tüm CSR parmak izini karşılaştır. PC'de onayladıktan sonra Worker seç, aktarım sınırını belirle, Başlat'a dokun. C2 gRPC portu 18444'tür. Anahtar Android Keystore içinde kalır. Yeniden eşleştirme yeni kimlik oluşturur. PC'den eski kimliği iptal et.

Flutter yalnızca ayar ve durum taşır. Kotlin görünürlüğü, şarj şartını ve imzalamayı yönetir. Rust gRPC ve QUIC oturumlarını yürütür. İstemci modu worker başlatmaz. P0'da model sorgusu ve arka plan servisi yoktur. Süreç kaybında C2 heartbeat süresinin dolmasını bekler. Tekrar başlatmadan önce panelde Offline durumunu doğrula.
