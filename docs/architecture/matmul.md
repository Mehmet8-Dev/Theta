# B2–B3 · İki worker ile F32 matris çarpımı

Bu demo, [B1 CPU çekirdeğini](runtime.md) iki ayrı worker sürecinde çalıştırır. C2 yalnızca planı yönetir ve raporları toplar. PC worker hem rank 0 olarak hesaplar hem de çıktıyı birleştirir. İlk sürümde girdi şekilleri sabittir. Model dosyası gerekmez.

## Tek komutla deneme

Docker Compose, Rust ve [yerel derleme araçları](../../README.md) hazırken depo kökünde çalıştır.

```bash
git submodule update --init third_party/ggml
tests/integration/c2-restart.sh --matmul
```

Test geçici PostgreSQL, etcd, C2 ve iki ayrı Linux worker kullanır. Her worker için yeni bir sertifika oluşturur. Aynı Start iki kez gönderilir. Sonuçta tek Completed kaydı, iki üye, eşleşen plan özeti ve sıfır U8 ölçümü aranır. Koşu JSON'u standart çıktıya yazılır. Geçici ortam çıkışta temizlenir.

## Mevcut kümede çalıştırma

İki güncel worker'ın Ready ve `theta.matmul.v1` yetenekli olduğunu doğrula. Merkez worker'ın `WORKER_QUIC_ADDR` adresini kullan. İki kimlik farklı olmalı. Diğer bağlı cihazlar işlemin dışında kalır.

1. Panelde **Koşu yönetimi → Dağıtık matris çarpımı** seç.
2. PC worker, QUIC adresi ve ikinci worker'ı seç. **Plan hazırla** ile katılımcıları sabitle.
3. Prepared durumunda **Başlat** düğmesine bas. 60 saniyelik süre hazırlıkta başlar.
4. Sonuçta çıktı boyutunu, mutlak hatayı ve rank başına tamponları kontrol et. Geçmişte işlem F32 MatMul olarak görünür.

CLI ile aynı akış için önce `infer-cli nodes` çıktısından kimlikleri al.

```bash
cli="${CARGO_TARGET_DIR:-target}/debug/infer-cli"
"$cli" nodes
"$cli" matmul "$HUB_ID" "$PC_IP:19444" "$PEER_ID"
"$cli" nodes
# plan.id değerini RUN_ID olarak ayarla. Prepared durumunda başlat.
"$cli" start "$RUN_ID"
"$cli" watch
# Gerekirse başka bir kabukta aynı CLI ile cancel RUN_ID gönder.
```

## Yürütme sözleşmesi

[Grafik derleyicisi](../../crates/coordinator/src/lib.rs) dış girdiler X ve W'ye sırasıyla 1 ve 2 kimliklerini verir. Her çıktı yeni bir tensor kimliği alır. İşlem sırası girdi bağımlılıklarından çıkarılır. Yalnızca aşağıdaki üç adımlı grafik kabul edilir. Döngü, eksik girdi, yinelenen adım veya çıktı, bilinmeyen operatör ve geçersiz bölüm sınırı reddedilir.

| Adım | İşlem | Girdi → çıktı | Davranış |
|---|---|---|---|
| 1 | Broadcast | 1 → 3 | Merkez X[4,8] matrisini yerelde tutar ve diğer worker'a 128 byte F32 yollar. |
| 2 | MatMul | 3, 2 → 4 | Rank 0 W[:,0..3], rank 1 W[:,3..7] dilimini oluşturur. GGML her süreçte yerel çarpımı çalıştırır. |
| 3 | Gather | 4 → 5 | Rank 1 Y[4,4] dilimini 64 byte olarak geri yollar. Merkez Y[4,3] ile sütun konumlarına göre Y[4,7] üretir. |

İki süreç de aynı sabit tohumdan (42) sıra düzeninde veri üretir. W'nin yalnızca atanmış sütunları yerel GGML girdisine yazılır. Birleştirme, dilimler ters sırayla gelse de doğru konumu kullanır. Çakışan, eksik veya kesik dilimler geçersizdir. Katkıların toplanması B4 kapsamındadır.

Merkez 28 elemanı bağımsız F64 skaler referansa karşı tek tek sınar. Her değer için `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)` gerekir. NaN ve sonsuz değerler reddedilir. İkinci worker merkezden doğrulama kapanışını almadan başarı bildiremez. C2 iki geçerli rapor olmadan başarı kaydetmez.

## Kabul kaydı

Linux loopback koşusu `b8a4552fc6046c293017c2580093c8bb` iki ayrı süreç, gRPC/mTLS ve gerçek QUIC soketleriyle tamamlandı.

| Ölçüm | Sonuç |
|---|---|
| Plan özeti | `88fe4537678439fbfaf556c3e539c8392de0bd16e0f9878020cbfc78017b85cf` |
| Rank 0 / rank 1 | [0,3) / [3,7) |
| En büyük mutlak hata | 7,211543 × 10⁻⁸ |
| Tensor havuzu tepe kullanımı | 2016 B / 2096 B |
| İşlem sonrası etkin tensor rezervasyonu | 0 B / 0 B |
| Uygulama verisi | 192 B, başlık ve protokol giderleri hariç |

Her rank için 64 KiB tensor bütçesi ve 128 B aktarım kapasitesi kontrol edilir. Tepe ölçümü Rust tensor havuzuna aittir. Süreç RSS'i, QUIC iç tamponları ve serileştirme kopyaları dahil değildir. PostgreSQL `runs.graph_summary` alanı şekli, plan özetini, bölüm sınırlarını ve rank raporlarını saklar. Rank 0 özeti birleşik çıktıya, rank 1 özeti yerel dilime aittir. Her yeni koşu yeni bir kimlik ve plan özeti alır.

Bu doğrulama doğruluk ve yaşam döngüsünü kapsar. Fiziksel cihazlar arası performans, GGUF ağırlık dağıtımı ve model inference henüz ölçülmedi.
