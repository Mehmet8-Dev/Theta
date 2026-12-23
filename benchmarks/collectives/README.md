# P0-B7 · Kolektif işlem ölçümleri

[Plan](../../docs/plans/P0-B.md) · [B4 doğruluk testi](../../docs/architecture/reduce.md) · [Ayrı U8 ağ deneyi](../../docs/research/wifi6.md)

Linux üzerinde Rust, Python 3 ve OpenSSL ile depo kökünden çalıştır.

```sh
cargo build --locked --release -p infer-collectives --example collective-bench
python3 -B benchmarks/collectives/run.py > /tmp/b7.jsonl
python3 -B -m unittest discover -s benchmarks/collectives
```

Varsayılan seri 2, 3 ve 5 rank ile 8192 ve 1048576 baytlık F32 vektörlerini kullanır. Her işlem ve boyut için yeni geçici sertifikalar ve ayrı süreçler açılır. Her grupta 10 ısınma ve 200 ölçüm turu aynı QUIC bağlantılarını kullanır. Özel seri için örneğin `--sizes 8192 65536 --warmup 20 --samples 500` ekle. CI kısa bir debug koşusuyla veri akışını denetler. Performans karşılaştırmaları için release kullan.

## Ölçüm sınırları

Rank 0 monoton saatle ölçer. Girdi hazırlığı, TLS bağlantısı ve son bağlantı kapanışı süre dışında kalır. Her eleman için beklenen değer rank ve konumdan hesaplanır. Küçük tam sayılar F32 içinde kesin temsil edilir. Taşıma için B4 MatrixLink, toplama için B4 ile aynı sıralı SUM kullanılır. C2, matmul, GGML ve U8 örnek tablosu bu mikro ölçüme girmez.

| İşlem | Zaman aralığı | Tur başına F32 yükü |
|---|---|---|
| Broadcast | Merkez gönderime başlar, tüm eşler vektörü doğrular ve merkez son onayı alır. | (rank − 1) × boyut |
| Reduce | Merkez 4 B başlatma sinyali yollar, katkıları toplar ve sonucu doğrular. | (rank − 1) × boyut |
| All-Reduce | Reduce ile başlar, toplamın dağıtımı ve son doğrulama onayıyla biter. | 2 × (rank − 1) × boyut |

## JSONL raporu

Her satır tek grubu temsil eder. `rounds` içindeki her satır sırasıyla sıfır tabanlı tur numarası, nanosaniye, merkezin UDP gönderim ve alım baytlarını verir. İlk `warmup` tur özet dışında kalır. `latency_ns` başarılı turların sıralı dizisinde yukarı yuvarlanan yüzde sırasını kullanır. Tek serinin p99 değeri değişken olabilir.

- `payload_bytes_per_round` yalnız vektörleri sayar. `udp_tx_bytes` ve `udp_rx_bytes` ölçülen başarılı turlarda Quinn sayaç farklarının toplamıdır. Başlıklar, kontrol trafiği ve tekrarlar dahildir. IP ve UDP başlıkları hariçtir. Gecikmiş ACK paketleri ölçüm penceresinin dışına çıkabilir.
- `peak_rss_bytes` Linux VmHWM değerini süreç ömrü boyunca ölçer. Rank sırasındaki bu tepeler eşzamanlı olmayabilir. `reserved_bytes` QUIC havuzundan ayrılan bütçedir. Kapanışta her rank tüm bütçenin geri geldiğini kontrol eder.
- Hata oranı `failed / attempted` olarak hesaplanır. Başlatılmayan turlar `skipped` alanındadır. Hazırlık, ısınma ve kapanış hataları da `error` alanına yazılır. Hatalı grupta süreçler durur ve betik sıfırdan farklı döner. Eksik seriyi kabul sonucu olarak kullanma.

## Kapsam

Linux loopback serisinde 18 grubun 3600 ölçüm turu doğrulandı. Ölçüm dosyalarını Git dışında sakla. Fiziksel seri A12 ve erişilebilir cihazları bekliyor. Yerel betik sadece 127.0.0.1 üzerinde çalışır. Ayrı makinelerde aynı rank programının argüman sırası `op bytes warmup samples rank hub:port pem pin0 pin1 ...` şeklindedir. Her rank yalnız kendi geçici PEM paketini ve ortak sıralı sertifika SHA-256 listesini alır. Her seri için yeni kimlikler kullan. Android uygulaması bu programı otomatik başlatmaz.
