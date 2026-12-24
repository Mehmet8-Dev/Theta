# Theta Worker

C2 panelinde cihaz eşleştirme daveti oluştur. “PC davetini indir” ile alınan theta.invite.json dosyasını güvenli olarak yeni bilgisayarın Downloads klasörüne aktar. Davet 120 saniye geçerlidir.

Windows x64 için arşivi açıp Theta.cmd çalıştır. Apple Silicon için arm64, Intel Mac için x64 tar.gz arşivini açıp Theta.command çalıştır. CSR SHA256 değerinin tamamını karşılaştır ve eşleşiyorsa panelde **Onayla** düğmesine bas. İlk bilgisayarın yerel IPv4 adresini gir. Worker terminal açıkken çalışır. Sonraki açılışlarda kayıtlı anahtar kullanılır. Ctrl+C ile durdur. Anahtar Windows’ta LocalAppData/Theta, macOS’te Library/Application Support/Theta altında kalır.

Paketler imzasız test derlemeleridir. İşletim sistemi güvenlik ayarlarını devre dışı bırakma. Worker açılışta sırasıyla CUDA, Vulkan ve CPU seçeneklerini dener. Windows x64 için NVIDIA sürücüsü ile CUDA, uyumlu Vulkan sürücüsüyle Vulkan kullanılabilir. macOS için Metal desteği yoktur. Yönetim ve PostgreSQL Linux sunucuda kalır.
