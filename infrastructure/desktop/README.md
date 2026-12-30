# Theta Worker

C2 panelinde cihaz eşleştirme daveti oluştur. “PC davetini indir” ile alınan theta.invite.json dosyasını güvenli olarak yeni bilgisayarın Downloads klasörüne aktar. Davet 120 saniye geçerlidir.

Windows x64 için arşivi açıp Theta.cmd çalıştır. Apple Silicon için arm64, Intel Mac için x64 tar.gz arşivini açıp Theta.command çalıştır. CSR SHA256 değerinin tamamını karşılaştır ve eşleşiyorsa panelde **Onayla** düğmesine bas. İlk bilgisayarın yerel IPv4 adresini gir. Worker terminal açıkken çalışır. Sonraki açılışlarda kayıtlı anahtar kullanılır. Ctrl+C ile durdur. Anahtar Windows’ta LocalAppData/Theta, macOS’te Library/Application Support/Theta altında kalır.

Paketler imzasız test derlemeleridir. İşletim sistemi güvenlik ayarlarını devre dışı bırakma. Windows x64 için NVIDIA sürücüsü ile CUDA, uyumlu Vulkan sürücüsüyle Vulkan kullanılabilir. Yönetim ve PostgreSQL Linux sunucuda kalır.

Apple Silicon arşivi, bağımsız Metal model stage’ini ve Core ML ve Metal 4 yardımcılarını `model/` altında içerir. Python 3.11 veya sonrası ile `./theta model apple` aygıtları raporlar, `./theta model run MODEL.gguf --backends metal:0` yerel stage’i başlatır. Dağıtık çalışma için ARM64 arşivini her Mac’e aç, SSH host anahtarlarını doğrula ve işçi stage’inin mutlak yolunu `--mac-stage` ile ver. TCP/mTLS varsayılan yoldur. Kablo, RDMA ve ANE kabul adımları arşivdeki `model/TODO.md` dosyasındadır.

`Theta.command`, paket içindeki stage’i C2 üyeliğine açar. Koordinatörde `--c2-worker NODE_ID --hub HUB_IPV4 --mac-ip WORKER_IPV4 --transport tcp` kullan. C2 operatör soketine uzaktan erişmek için `--c2-ssh USER@HOST --c2-data /ABSOLUTE/PATH/TO/C2/var` ekle. Worker kendi model parçasını C2’den alır. Worker bellek sınırı `WORKER_LIMIT_MIB` ile ayarlanır.
