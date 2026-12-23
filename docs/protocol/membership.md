# A4 · İki Linux worker ile küme denemesi

A4'te hazırlık ve iptal akışları gerçek mTLS bağlantıları üzerinden çalışır. `Prepared` her katılımcının kimlik, sıra, bütçe ve oturumunu doğruladığını gösterir. Bu bölümdeki kısa plan komutu veri göndermez. [A5 ağ testi](../../benchmarks/network/README.md) için merkez kimliğini, UDP adresini ve tur sayısını ekle.

## Başlatma

1. Depo kökünde [PostgreSQL ve etcd kurulumu](../../infrastructure/docker/README.md) ile ortamı hazırla. Sağlık testi için açtığın bir C2 süreci varsa durdur. Yeni C2 süreci aynı DATABASE_URL değerini kullanmalı.
2. [Eşleştirme adımlarını](enrollment.md) iki kez uygulayıp ayrı kimlikler oluştur. Çıktı dosyalarına `var/one.pem` ve `var/two.pem` adlarını ver. Yeni paketler istemci anahtarını, sertifikasını ve herkese açık CA sertifikasını içerir. Eski A3 paketlerinde kök eksikse yenileme komutuyla yeni paket üret. C2 özel anahtarını worker'a kopyalama.
3. Aşağıdaki ilk komutu bir kez, uzun süren üç süreci ayrı terminallerde çalıştır.

```bash
cargo build --locked -p c2-server -p worker-daemon -p infer-cli
C2_GRPC_ADDR=127.0.0.1:18444 cargo run --locked -p c2-server
cargo run --locked -p worker-daemon -- 127.0.0.1:18444 var/one.pem
WORKER_LIMIT_MIB=128 cargo run --locked -p worker-daemon -- 127.0.0.1:18444 var/two.pem
```

C2_GRPC_ADDR yoksa önceki sağlık ve liderlik modu korunur. LAN kullanırken loopback yerine PC'nin yerel adresini seç. Yönetim komutları PC'deki `$C2_DATA_DIR/control.sock` üzerinden çalışır. Varsayılan dizin `var`, Unix soketinin izinleri 0600. CLI ve C2 aynı dizini kullanmalı.

## Planı inceleme ve iptal

```bash
cargo run --locked -p infer-cli -- nodes
cargo run --locked -p infer-cli -- plan 8192
cargo run --locked -p infer-cli -- watch
# İzlemeyi Ctrl+C ile durdur. Çıktıdaki plan.id değerini kullan.
cargo run --locked -p infer-cli -- cancel PLAN_ID
```

- `nodes` bir JSON anlık görüntüsü verir. `watch` saniyede bir kontrol edip değişiklikleri yazdırır. Eksik sensörler null görünür. CPU şu anda uygulanmış tek worker backend'idir.
- `plan` 1–16777216 byte arası yük için uygun tüm worker'ları NodeId sırasıyla seçer. En az iki, en çok 256 üye gerekir. Varsayılan kontrol yükü 8192 byte. `excluded` alanı elenme nedenini gösterir.
- Kullanılabilir bütçe, sistemdeki boş kapasite ile WORKER_LIMIT_MIB (varsayılan 256) değerinin küçüğünden WORKER_RESERVE_MIB (varsayılan 16) çıkarılarak bulunur. Alt sınır sıfırdır.
- Aynı anda tek geçici plan tutulur. `Preparing → Prepared → Cancelling → Cancelled` geçişlerini takip et. Plan 60 saniye sonra veya üye kaybında iptal edilir. Katılımcı değişimi yeni plan gerektirir. C2 yeniden başlatıldığında geçici plan saklanmaz.

## Oturum ve hata davranışı

C2 sertifika parmak izini PostgreSQL kaydıyla eşleştirir. Her kayıt yeni oturum ve süreli etcd anahtarı alır. Worker iki saniyede bir güncel bütçe ve sensör değerlerini bildirir. Altı saniye sessizlikte Suspect, on saniyede Offline olur. Ağ hatası sonrası tekrar kayıt denenir. Aynı kimlikle yeni kayıt eski süreci devreden çıkarır. Yetki iptali kalıcı hatadır. Yeni sertifika için worker yeniden başlatılır.

`tests/integration/c2-restart.sh` izole bir Compose projesinde önce C2 devrini, ardından iki worker'ı sınar. Oturum değiştirme testinde ikinci worker'ın limiti 16 MiB'a düşürülür. Rezerv sonrası bütçesi sıfır olduğu için bir sonraki seçimden çıkarılmalıdır.
