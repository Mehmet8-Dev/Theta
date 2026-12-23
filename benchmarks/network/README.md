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

Normal bitişte PostgreSQL'de runs ve run_members birlikte kaydedilir. Başarılı turların benchmark_samples kayıtlarında node_id merkezi, payload_bytes eş başına boyutu gösterir. Plan ve üyeler dağıtımdan önce kaydedilir. C2 çökerse yeni lider yarım işi Interrupted olarak kapatır.

## Tekrarlanabilir testler

`cargo test -p infer-transport -p c2-server --locked` hatalı başlık, yetki, iptal, zaman aşımı ve terminal durum testlerini çalıştırır. `tests/integration/c2-restart.sh` geçici PostgreSQL ve etcd ortamında üç worker ile aynı sürücüyü, kimlik iptalini ve SQL örnek sayılarını sınar.

## A9 ölçüm sürücüsü

```bash
tests/integration/c2-restart.sh --n0
python3 benchmarks/network/report.py
```

N0 geçici Compose ortamında iki Linux worker ile üç tekrar yapar. Sonuçlar Git dışındaki `benchmarks/results/<run_id>/` dizinindedir. Raporu aynı ham dosyalardan yeniden üretmek için `python3 benchmarks/network/report.py DIZIN` çalıştır. Kaynak sürümü, grup, ağ profili ve yük ayrı tutulur.

Mobil deneylerde [matrise](../../docs/research/wifi6.md) göre yalnızca ilgili worker'ları aç. PC worker ve sürücü aynı `WORKER_BENCH_DIR` dizinini kullanmalı. Cihaz seri numarası, SSID, anahtar veya davet içermeyen `var/ortam.json` dosyasına her cihazın takma adını, node kimliğini, modelini, sistem sürümünü, bağlantı tipini, bant ve sinyalini, PC güç profilini ve ortam trafiğini yaz. Ölçemediğin değerlerin nedenini belirt.

```bash
export WORKER_BENCH_DIR="$PWD/var/traces"
python3 benchmarks/network/experiment.py N1 "$HUB_ID" "$PC_IP:19444" --peers 1 --environment var/ortam.json
python3 benchmarks/network/experiment.py N2 "$HUB_ID" "$PC_IP:19444" --peers 4 --environment var/ortam.json
python3 benchmarks/network/report.py
```

N1'i her cihazla, N2'yi iki ve dört eşle, N3'ü bir, iki ve dört eşle çalıştır. N3'te ayrıca `--cancel` kullan. N4 dört eşle 15 dakika boyunca yeni planlar başlatır. Her planın hazırlık ve kapanış aralığı vardır. N5 dört eşle çalışırken çıkacak uyarıda bir telefonun Wi-Fi bağlantısını kes ve ikinci uyarıda geri aç. Yeni koşuyla toparlanmayı doğrula.

1000 turluk protokol sınırından dolayı küçük yükte 20 ısınma ve 980 ölçüm, büyük yükte 3 ısınma ve 30 ölçüm alınır. Kurulum süresi merkezin bağlantı beklemeye başlamasından grubun tamamlanmasına kadardır. Son rank, doğrulama süresi, plan başına desen tohumu ve ayrılan uygulama tamponu CSV'dedir. Tampon değeri sürecin RSS'i değildir. N4 sıcaklıkları plan başlangıcında alınır. Başarısız koşuların planlanan turları paydaya girer. Doğrulanmamış kısmi turlar için süre tahmin edilmez.
