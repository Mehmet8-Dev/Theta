# A5 · QUIC ağ deneyi

Bu deney C2 kontrol kanalını ve gerçek UDP soketlerini kullanır. Veri, PC worker ile diğer worker'lar arasında gider. PC, bir turda aynı büyüklükteki U8 yükü tüm eşlere eşzamanlı gönderir ve geri alır. Model dosyası gerekmez.

## Hazırlık

1. [A4 kurulumu](../../docs/protocol/membership.md) ile C2 ve iki veya daha fazla Linux worker için farklı kimlikler oluştur. A5 öncesi sertifikaya sahip **merkez worker** için [yenileme](../../docs/protocol/enrollment.md) yap. Yeni sertifikada TLS sunucu rolü ve `worker.infer` DNS adı bulunur.
2. Merkez worker'ı aşağıdaki ortam değişkeniyle başlat. Diğer worker'lar A4 komutunu kullanır. Aynı PC'de localhost seç. LAN denemesinde 127.0.0.1 yerine PC'nin erişilebilir yerel IP'sini kullan ve yalnızca test ağından seçilen UDP portuna izin ver.
3. Merkez worker'ın kimliği eşleştirme çıktısındaki 32 karakterlik node ID'dir. Diğer uygun worker sayısını `--peers` ile ver. C2 uygun tüm worker'ları seçer. Beklenen sayı uyuşmazsa sürücü planı iptal eder.

```bash
cargo build --locked -p c2-server -p worker-daemon -p infer-cli
WORKER_QUIC_ADDR=127.0.0.1:19444 cargo run --locked -p worker-daemon -- 127.0.0.1:18444 var/one.pem

# Ayrı terminalde HUB_ID değerini gerçek node ID ile değiştir.
cargo run --locked -p infer-cli -- nodes
python3 benchmarks/network/run.py HUB_ID 127.0.0.1:19444 --peers 1 --rounds 2
# İkinci eş de Ready olduğunda
python3 benchmarks/network/run.py HUB_ID 127.0.0.1:19444 --peers 2 --rounds 10 --bytes 8192
```

Varsayılan yükler 8192 ve 16777216 byte. Sürücü JSON Lines üretir. `elapsed_us` dizisi tur sırasındadır. p50 ve p95 en yakın üst sıradan hesaplanır. Süre ilk gönderimden son yanıtın FIN'ine kadardır. TLS kurulumu, yük üretimi ve geri dönen verinin içerik doğrulaması bu süreye girmez. Her turun tüm yanıtları byte düzeyinde doğrulanır. Bozuk koşu başarı örneği üretmez.

`network` etiketi merkez IP adresine göre loopback veya non-loopback olur. İkisi de gerçek QUIC soketleridir. Non-loopback tek başına farklı fiziksel cihazlarda Wi-Fi kullanıldığını kanıtlamaz. CI'daki az sayıda tur doğruluk içindir. Performans karşılaştırması için [A9 ölçüm planını](../../docs/research/wifi6.md) uygula.

## Elle yönetim

```bash
cargo run -p infer-cli -- plan 8192 HUB_ID 127.0.0.1:19444 10
cargo run -p infer-cli -- nodes
# Prepared durumunda
cargo run -p infer-cli -- start PLAN_ID
# Çalışırken gerekirse
cargo run -p infer-cli -- cancel PLAN_ID
```

Bir plan 60 saniyeyle sınırlıdır. Bu süre hazırlık ve operatör bekleyişini de kapsar. En fazla 1000 tur seçilebilir. Eş başına bir yük tamponu turlar boyunca tekrar kullanılır. Merkezde gereken uygulama belleği eş sayısı × yük boyutudur. Quinn, TLS ve işletim sisteminin kendi bellek kullanımı bu rezervasyona dahil değildir. Oturum, sertifika veya worker kaybında yeni katılımcı eklenmez.

Normal bitişte PostgreSQL'de runs ve run_members birlikte kaydedilir. Başarılı turların benchmark_samples kayıtlarında node_id merkezi, payload_bytes eş başına boyutu gösterir. A5'te çalışan plan RAM'dedir. C2 sonuç kaydından önce kapanırsa o koşu geri yüklenmez.

## Tekrarlanabilir testler

`cargo test -p infer-transport -p c2-server --locked` hatalı başlık, yetki, iptal, zaman aşımı ve terminal durum testlerini çalıştırır. `tests/integration/c2-restart.sh` geçici PostgreSQL ve etcd ortamında üç worker ile aynı sürücüyü, kimlik iptalini ve SQL örnek sayılarını sınar.
