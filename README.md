# Dağıtık AI inference

Bir PC ile üç Android telefon ve bir tableti aynı yerel ağda kullanan, GGML tabanlı özel inference runtime'ı için çalışma alanı. PC, C2 sunucusunu ve ayrı bir worker sürecini barındırır. C2 şu anda yerel CLI ile yönetilir. Web paneli A7 kapsamındadır. Android cihaz bir istemci, bir worker veya ikisi birden olabilir.

**Mevcut durum** • Linux üzerinde C2, bağımsız worker süreçleriyle mTLS üzerinden gRPC bağlantısı kurar. Üyelik, kaynak raporu, sabit katılımcılı plan hazırlığı ve iptal çalışır. A5 ile QUIC üzerinden doğrulanmış sentetik U8 aktarımı ve PostgreSQL sonuç kaydı eklendi. Android, React ve GGML henüz uygulanmadı.

## Başlangıç

[PostgreSQL, etcd ve C2 çalıştırma kılavuzu](infrastructure/docker/README.md) yerel kurulum ve yeniden başlatma adımlarını içerir. [A3 cihaz keşfi ve eşleştirme](docs/protocol/enrollment.md) PC üzerinde ayrı bir yönetim komutuyla çalışır.

| Soru | Belge |
|---|---|
| QUIC aktarımını nasıl ölçerim? | [A5 ağ deneyi ve komutları](benchmarks/network/README.md) |
| İki worker ile nasıl denerim? | [A4 kayıt, plan ve iptal](docs/protocol/membership.md) |
| Hangi iş hangi sırada tamamlanacak? | [P0 bağımlılıkları ve teslimler](docs/P0.md) |
| Durum nerede tutulur, hata olursa ne yapılır? | [Sistem mimarisi](docs/architecture/system.md) |
| GGML, Rust ve llama.cpp sınırı nerede? | [Runtime tasarımı](docs/architecture/runtime.md) |
| Cihaz nasıl katılır, tensor nasıl taşınır? | [v1 protokol taslağı](docs/protocol/v1.md) |
| Hangi kararlar sabit, hangileri ölçüm bekliyor? | [Karar kayıtları](docs/adr/README.md) |
| Wi-Fi 6 üzerinde hangi karşılaştırmalar yapılacak? | [Deney planı](docs/research/wifi6.md) |
| P0 hangi kanıtlarla kapanır? | [Kabul ve arıza testleri](docs/acceptance.md) |

## Derleme ve test

Depo kökünde Rust 1.88 veya uyumlu daha yeni bir sürüm ve bir sistem bağlayıcısı, pkg-config ve OpenSSL geliştirme dosyaları ile çalıştır.

```sh
cargo fmt --all --check
cargo check --workspace --all-targets --all-features --locked
cargo test --workspace --all-features --locked
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
tests/integration/c2-restart.sh
```

Rust testleri sistemde protoc veya çalışan bir veritabanı servisi gerektirmez. Protoc sürümü Cargo ile sabitlenir. İlk derlemeden sonra `cargo test -p infer-protocol --locked --offline` ile sözleşme kontrollerini tekrarla. Son komut ayrıca Docker Compose, Python 3, OpenSSL ve curl gerektirir. Özel anahtarlar, cihaz verileri, model dosyaları ve ölçüm çıktıları Git'e eklenmez.

## Dizinler

- `apps/` C2, PC worker, komut satırı, React paneli ve Flutter uygulaması.
- `crates/` protokol, kimlik, koordinasyon, taşıma ve inference bileşenleri.
- `backends/` GGML bağları ve CPU, CUDA, Vulkan adaptörleri.
- `proto/*/v1/` dört ayrı sözleşme alanı.
- `infrastructure/` yerel servis tanımları ve izleme ayarları.
- `benchmarks/` ağ, tensor, kolektif iletişim ve inference deneyleri.
- `tests/` entegrasyon, dağıtık sistem ve arıza testleri.
- `docs/` çalışma planı, mimari, kararlar ve araştırma.
