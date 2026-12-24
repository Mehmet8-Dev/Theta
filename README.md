# Θ Theta

Yerel ağdaki cihazlarla dağıtık AI inference.

Bir PC ile üç Android telefon ve bir tableti aynı yerel ağda kullanan, GGML tabanlı özel inference runtime'ı için çalışma alanı. PC, C2 sunucusunu ve ayrı bir worker sürecini barındırır. Worker yönetimi CLI veya yerel React paneli üzerinden yapılır. Metin üretimi için CLI araçları doğrudan [C2 yerel API’sine](benchmarks/inference/c6/README.md) bağlanır.

**[P0 açık](docs/MVP.md).** Linux süreçleri arasında gRPC kontrolü, mTLS ile QUIC aktarımı, iptal ve PostgreSQL geçmişi çalışıyor. Android ARM64 debug paketi üretildi. Fiziksel Android ve Wi-Fi deneyleri bekliyor. Ağ deneyleri sentetik U8 verisi taşıyor. [B1](docs/architecture/runtime.md#b1--yerel-f32-çarpımı) ile tek cihazda GGML F32 matris çarpımı çalışıyor. [B2–B3](docs/architecture/matmul.md) ile iki worker gerçek QUIC üzerinden tek matris çarpımını paylaşabiliyor. [B4](docs/architecture/reduce.md) ile 2, 3 ve 5 Linux worker üzerinde Reduce ve All-Reduce doğrulandı. [B5](docs/architecture/weighted.md) ile C2, cihaz profillerine göre K dilimlerini seçebiliyor. [B6](tests/fault-injection/README.md) ile worker kaybında grup durduruluyor ve yeni planla yeniden çalışabiliyor. [C2 yerel örneği](benchmarks/inference/c2/README.md) Stories260K ile çok adımlı metin üretir. [C4](benchmarks/inference/c4/README.md) aynı modelin ileri geçişini 2–4 Linux CPU sürecine dağıtır. [C5](benchmarks/inference/c5/README.md) ile bu süreçler ortak token seçimi ve yerel KV önbellekleriyle metin üretir.

## Başlangıç

[CUDA, Vulkan ve Android GPU](docs/quick-start.md#gpu) için `./theta doctor --backend cuda:0` veya `./theta doctor --backend vulkan:0` çalıştır.

[Hızlı kurulum](docs/quick-start.md) ile `./theta up` çalıştır. Yeni PC için `./theta add pc kullanıcı@IP`, Android için `./theta add android` veya `./theta add android --usb` kullan.

Kalıcı kurulum için `./theta doctor` ve `./theta install --autostart` kullan. [Güncelleme, sistem servisleri, toplu Android kurulumu ve yedekler](docs/quick-start.md#kalıcı-linux-kurulumu) · [Windows x64 ve macOS ARM64 worker](infrastructure/desktop/README.md)

[PostgreSQL, etcd ve C2 çalıştırma kılavuzu](infrastructure/docker/README.md) yerel kurulum ve yeniden başlatma adımlarını içerir. [A3 cihaz keşfi ve eşleştirme](docs/protocol/enrollment.md) PC üzerinde ayrı bir yönetim komutuyla çalışır.

| Soru | Belge |
|---|---|
| İki worker tek bir matrisi nasıl çarpar? | [Grafik, dağıtık F32 çarpımı ve kabul kaydı](docs/architecture/matmul.md) |
| QUIC aktarımını nasıl ölçerim? | [A5 ağ deneyi ve komutları](benchmarks/network/README.md) |
| İki worker ile nasıl denerim? | [A4 kayıt, plan ve iptal](docs/protocol/membership.md) |
| Sıradaki işler neler? | [Ana plan](docs/MVP.md) · [Altyapı](docs/plans/P0-A.md) · [Hesaplama](docs/plans/P0-B.md) · [Inference](docs/plans/P0-C.md) · [P1](docs/plans/P1.md) |
| Altyapı nasıl doğrulanıyor? | [P0-A iş listesi](docs/P0.md) |
| Durum nerede tutulur, hata olursa ne yapılır? | [Sistem mimarisi](docs/architecture/system.md) |
| GGML, Rust ve llama.cpp sınırı nerede? | [Runtime tasarımı](docs/architecture/runtime.md) |
| Cihaz nasıl katılır, tensor nasıl taşınır? | [v1 protokol taslağı](docs/protocol/v1.md) |
| Hangi kararlar sabit, hangileri ölçüm bekliyor? | [Karar kayıtları](docs/adr/README.md) |
| Wi-Fi 6 üzerinde hangi karşılaştırmalar yapılacak? | [Deney planı](docs/research/wifi6.md) |
| P0 hangi kanıtlarla kapanır? | [Kabul ve arıza testleri](docs/acceptance.md) |

## Derleme ve test

Depo kökünde Rust 1.88 veya uyumlu daha yeni bir sürüm ve bir sistem bağlayıcısı, pkg-config ve OpenSSL geliştirme dosyaları ile çalıştır. GGML için CMake, Make ve C/C++ derleyicileri gerekir. İlk derlemeden önce ve GGML sürümü değiştiğinde sabitlenmiş alt modülü al.

```sh
git submodule update --init third_party/ggml
cargo test --locked -p infer-tensor -p infer-cpu
cargo fmt --all --check
cargo check --workspace --all-targets --all-features --locked
cargo test --workspace --all-features --locked
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
tests/integration/c2-restart.sh
tests/integration/c2-restart.sh --matmul
```

Rust testleri sistemde protoc veya çalışan bir veritabanı servisi gerektirmez. Protoc sürümü Cargo ile sabitlenir. İlk derlemeden sonra `cargo test -p infer-protocol --locked --offline` ile sözleşme kontrollerini tekrarla. Entegrasyon testleri ayrıca Docker Compose, Python 3, OpenSSL ve curl gerektirir. Özel anahtarlar, cihaz verileri, model dosyaları ve ölçüm çıktıları Git'e eklenmez.

## Dizinler

- `apps/` C2, PC worker, komut satırı, React paneli ve Flutter uygulaması.
- `crates/` protokol, kimlik, koordinasyon, taşıma ve inference bileşenleri.
- `backends/` GGML bağları ve CPU, CUDA, Vulkan adaptörleri.
- `proto/*/v1/` dört ayrı sözleşme alanı.
- `infrastructure/` yerel servis tanımları ve izleme ayarları.
- `benchmarks/` ağ, tensor, kolektif iletişim ve inference deneyleri.
- `tests/` entegrasyon, dağıtık sistem ve arıza testleri.
- `docs/` çalışma planı, mimari, kararlar ve araştırma.

## PC ve Android ile ilk koşu

[İkinci Linux PC’yi worker olarak ekle](docs/protocol/second-pc.md)

1. [Docker kılavuzu](infrastructure/docker/README.md) ile PostgreSQL ve etcd'yi başlat. Aynı kabukta `DATABASE_URL` ve `POSTGRES_PASSWORD` yüklü kalsın. Çalışan C2 varsa ikinci süreç açmadan önce durdur.
2. [PC eşleştirmesiyle](docs/protocol/enrollment.md) bir kez `var/worker.pem` üret. C2'yi aşağıdaki ayarlarla depo kökünden başlat. `PC_IP` için yerel ağ arayüzündeki gerçek IP'yi kullan. Paneli yalnız PC'den aç. Telefonlardan TCP 18443 ve 18444 ile UDP 19444 erişimi gerekir.

```bash
export PC_IP=192.168.1.20
npm --prefix apps/dashboard ci
npm --prefix apps/dashboard run build
cargo build --locked -p c2-server -p infer-cli -p worker-daemon
(umask 077; test -f var/operator || openssl rand -hex 32 > var/operator)
C2_WEB_TOKEN="$(cat var/operator)" C2_GRPC_ADDR="$PC_IP:18444" \
    "${CARGO_TARGET_DIR:-target}/debug/c2-server"
```

3. İkinci kabukta aynı `PC_IP` ve varsa `CARGO_TARGET_DIR` değerlerini ayarla. PC worker'ı başlat.

```bash
export WORKER_BENCH_DIR="$PWD/var/traces"
mkdir -p "$WORKER_BENCH_DIR"
WORKER_QUIC_ADDR="$PC_IP:19444" "${CARGO_TARGET_DIR:-target}/debug/worker-daemon" \
    "$PC_IP:18444" var/worker.pem
```

4. [Panelde](http://127.0.0.1:18081) `var/operator` içeriğiyle oturum aç. İlk hazır cihazın kimliğini merkez olarak sakla. **Cihaz eşleştir** ile `PC_IP:18443` adresinde davet oluştur. [Android uygulamasında](apps/mobile/README.md) QR okut. Parmak izleri eşleşiyorsa ilk 12 haneyi PC'de onayla. Her cihaz için ayrı davet kullan.
5. Telefonda Worker modunu başlat. Panelde PC worker'ı, `PC_IP:19444`, 8 KiB ve 5 tur seç. **Plan hazırla** ve ardından **Başlat** ile doğrulanmış sonucu geçmişte kontrol et. Grup tüm uygun cihazlardan oluşur. Dışarıda kalacak cihazları önce duraklat.
6. 16 MiB ile uzun bir koşu başlatıp **İptal et** düğmesini dene. Cihaz kaybı için ayrı bir koşuda tek telefonu duraklat. İlk işin başarısız olduğunu ve yeni grubun farklı bir kimlik aldığını doğrula. Bir cihazı kalıcı olarak çıkarmak için ayrıntısından sertifikasını iptal et.

## İzleme

C2 paneli açıkken `http://127.0.0.1:18081/metrics` aynı makinede oturumsuz toplu değerler sunar. Prometheus'u [örnek yapılandırma](infrastructure/prometheus/prometheus.yml) ile PC'de çalıştır. Grafana'da yerel Prometheus veri kaynağını ekle ve [panel JSON dosyasını](infrastructure/grafana/infer.json) içe aktar. Gözlemler saniyelik anlık durumlardan türetilir. Hızlı geçişler kaçabilir. Kesin koşu geçmişi PostgreSQL'dedir.

## Yedekleme ve geri dönüş

Aktif işleri durdur, C2 ve worker'ları kapat. Docker kılavuzundaki ortamı yükle. Yeni ve erişimi sınırlı bir dizin kullan.

```bash
umask 077
backup=$(mktemp -d "$HOME/infer-backup.XXXXXX")
compose_file=infrastructure/docker/compose.yaml
docker compose -f "$compose_file" exec -T postgres pg_dump -U infer -Fc infer > "$backup/infer.dump"
cp var/ca.pem var/worker.pem "$backup/"
```

Yedeği şifreli ortamda tut. Aynı CA birden fazla aktif kümede çalışmasın. Boş bir geri dönüş veritabanı ve yeni bir C2 dizini kullan.

```bash
docker compose -f "$compose_file" exec -T postgres createdb -U infer infer_restored
docker compose -f "$compose_file" exec -T postgres pg_restore --exit-on-error --no-owner \
    -U infer -d infer_restored < "$backup/infer.dump"
export C2_DATA_DIR="$PWD/var/restored"
mkdir -m 700 "$C2_DATA_DIR" && cp "$backup"/*.pem "$C2_DATA_DIR/"
export DATABASE_URL="postgres://infer:${POSTGRES_PASSWORD}@127.0.0.1:15432/infer_restored"
```

Yeni operatör anahtarı üret. Yedekten sonraki sertifika iptallerini yeniden uygula. C2'yi yukarıdaki gibi başlat, CLI kabuğunda da aynı C2_DATA_DIR değerini kullan. Worker'ı geri yüklenen PEM ile aç. Eski etcd lease'lerini yükleme. Yeni epoch, geçmiş ve yeni heartbeat sonrası Ready durumunu kontrol et. Android anahtarı cihazdan taşınmaz. CA kayıpsa yeni kümede yeniden eşleştirme gerekir.

## Lisans

Theta kaynak kodu [GNU Affero General Public License v3.0](LICENSE) kapsamında yayımlanır. SPDX kimliği `AGPL-3.0-only` olarak belirlenmiştir. [Kaynak kodu](https://github.com/Mehmet8-Dev/Theta) herkese açıktır. Üçüncü taraf bağımlılıkların ve model ağırlıklarının lisanslarını ayrı kontrol et.
