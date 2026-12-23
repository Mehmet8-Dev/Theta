# P0-B4 · Reduce ve All-Reduce

[Plan](../plans/P0-B.md) · [Protokol](../protocol/v1.md) · [B3 karşılaştırması](matmul.md)

PC worker rank 0 olarak X[4,8] girdisini yayınlar. Her worker seed 42 ile aynı W akışından yalnızca kendi K aralığına düşen satırları alır. GGML ile `X[:,a:b] × W[a:b,:]` hesaplar. Her katkı 28 F32 elemandan oluşur. Rank 0 kendi katkısını ve diğer katkıları artan rank sırasıyla birer kez toplar. C2 planı ve raporları yönetir. Tensorlar doğrudan worker'lar arasında taşınır.

Reduce'da merkez her elemanı bağımsız F64 çarpımıyla karşılaştırır. Kabul sınırı `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)`. All-Reduce'da merkez doğruladığı Y'yi dağıtır. Her worker aynı kontrolü yapar. C2 tüm raporlarda aynı çıktı SHA-256 özetini ve en büyük hatayı bekler.

## Çalıştırma

Panelde işlem türünü, PC worker'ı, erişilebilir QUIC adresini ve 1–4 eşi seç. Plan hazır olunca başlat. CLI örneği aynı PC'de bir merkez ve iki eş kullanır. Kimlikleri `infer-cli nodes` ile öğren.

```sh
infer-cli allreduce "$HUB" 127.0.0.1:19444 "$PEER1" "$PEER2"
infer-cli watch
# Prepared durumunda başka bir terminalde
infer-cli start "$RUN_ID"
```

Yalnız merkezde toplamak için `reduce` kullan. CLI'daki eş sırası rank sırasını belirler. Tüm worker'ların `theta.sum.v1` desteği gerekir.

## Linux süreç testi

`tests/integration/c2-restart.sh --sum` aynı PC'de beş ayrı worker, C2, PostgreSQL ve etcd kullanır. Her grup iki işlemde de aynı çıktı özetini üretti. Altı koşunun 20 rank raporunda kalan etkin tensor rezervasyonu 0 B oldu.

| Rank | K genişlikleri | Reduce / All-Reduce veri yükü | En büyük mutlak hata | Rank sırasıyla tensor havuzu tepesi (B) |
|---:|---|---:|---:|---|
| 2 | 4+4 | 240 / 352 B | 1,089 × 10⁻⁷ | 2048, 2048 |
| 3 | 3+3+2 | 480 / 704 B | 1,089 × 10⁻⁷ | 1976, 1976, 1904 |
| 5 | 2+2+2+1 | 960 / 1408 B | 1,295 × 10⁻⁷ | 1904, 1904, 1904, 1832, 1832 |

Veri yükü merkezdeki F32 gönderim ve alımlarının toplamıdır. Protokol ek yükünü içermez. Havuz tepesi süreç belleğinin yalnız bir kısmını kapsar. Bu küçük örnek sayısal doğruluğu sınar. Wi-Fi 6 gecikmesi, fiziksel Android ve model hızlanması henüz ölçülmedi.
