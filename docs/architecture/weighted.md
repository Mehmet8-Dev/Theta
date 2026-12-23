# P0-B5 · Ağırlıklı K bölümleme

[Plan](../plans/P0-B.md) · [B4 temel koşusu](reduce.md) · [Zamanlayıcı](../../crates/scheduler/src/partition.rs)

## Kullanım

C2'nin veri dizininde `partition.json` oluştur. Varsayılan yol `var/partition.json`. Örnekteki iki kimliği `infer-cli nodes` çıktısındaki merkez ve eş kimlikleriyle değiştir. Her ek eş için bir kayıt ekle. Profil dosyasını Git dışında tut.

```json
{
  "source": "synthetic",
  "hub": "HUB_ID",
  "block": 2,
  "nodes": {
    "HUB_ID": {
      "compute_ns_per_k": 10,
      "reduce_network_ns": 0,
      "allreduce_network_ns": 0,
      "slice_bytes": 576
    },
    "PEER_ID": {
      "compute_ns_per_k": 30,
      "reduce_network_ns": 5,
      "allreduce_network_ns": 10,
      "slice_bytes": 576
    }
  }
}
```

```sh
infer-cli weighted-allreduce "$HUB" 127.0.0.1:19444 "$PEER"
infer-cli watch
# Prepared durumunda başka bir terminalde
infer-cli start "$RUN_ID"
```

Yalnızca merkezde toplamak için `weighted-reduce` kullan. Panelde Reduce veya All-Reduce seçip **K dağılımı** alanını **Ağırlıklı** yap. Varsayılan eşit dağılım profil gerektirmez.

C2, ağırlıklı plan oluşturulurken dosyayı okur. Profil kaynağı, maliyetler ve eşit dağılımla karşılaştırma PostgreSQL'de `graph_summary.partition` alanına kaydedilir. Seçilen sınırlar plan özetine dahil edilir. Dosyanın sonradan değişmesi çalışan grafiği etkilemez. Eksik profil, farklı merkez, sıfır işlem maliyeti, geçersiz hizalama veya yetersiz bellek durumunda CLI gerekçeyi gösterir.

## Maliyet ve sınırlar

Her rank için tahmini süre `network_ns + compute_ns_per_k × genişlik`. B4'te taşınan X ve Y boyutları K diliminden bağımsız olduğu için ağ maliyeti işlem türüne göre sabittir. `slice_bytes`, X dilimi, W dilimi ve paketlenmiş W transpozu için ayrılan üst sınırdır. F32 örneğinde her K birimi (4 + 2 × 7) × 4 = 72 B gerektirir. C2 ayrıca canlı kullanılabilir bellekten 64 KiB tensor havuzunu ve QUIC tamponlarını kontrol eder.

Zamanlayıcı her rank'a en az bir tam blok verir. Blok genişliği K'yi kalansız bölmelidir. İkili arama, tüm blokların belleğe sığdığı en kısa ortak bitiş süresini bulur. Eşdeğer çözümlerde genişlikler olabildiğince dengelenir. Artan bloklar rank sırasıyla atanır. Aynı blok boyutuyla eşit paylaşım belleğe sığmıyorsa `equal_ns` değeri null olur.

## Linux kabulü

`tests/integration/c2-restart.sh --weighted` beş Linux süreciyle altı gerçek GGML ve QUIC koşusu çalıştırır. İlk iki rank yukarıdaki maliyetleri, ek rank'lar K başına 60 ns ve eşle aynı ağ maliyetlerini kullanır. Blok genişliği iki rank için 2, diğer gruplar için 1'dir.

| Rank | Eşit K | Ağırlıklı K | F64'e göre en büyük mutlak hata |
|---:|---|---|---:|
| 2 | 4+4 | 6+2 | 1,089 × 10⁻⁷ |
| 3 | 3+3+2 | 5+2+1 | 1,075 × 10⁻⁷ |
| 5 | 2+2+2+1 | 3+2+1+1+1 | 2,267 × 10⁻⁷ |

Üç grupta da sentetik en uzun süre tahmini Reduce için 125 ns'den 65 ns'ye, All-Reduce için 130 ns'den 70 ns'ye düştü. Bu değerler yalnızca seçilen örnek profillerin hesap sonucudur. Gerçek hızlanma henüz ölçülmedi.

Fiziksel kabul için [A11](../plans/P0-A.md) aşamasında aynı GGML F32 şekli ve cihaz grubu için işlem ve aktarım sürelerini ölç. K başına işlem maliyetini ve moda özgü toplam ağ maliyetini girerek `source` değerini `measured` yap. C2 kaynak etiketini operatörden alır. Cihaz grubu veya bağlantı değiştiğinde profili yenile. Eşit ve ağırlıklı planların gerçekleşen sürelerini ayrıca karşılaştır.
