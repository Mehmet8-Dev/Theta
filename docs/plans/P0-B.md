# P0-B · Dağıtık hesaplama motoru

[Ana plan](../MVP.md) · [GGML çalışma zamanı](../architecture/runtime.md) · [B2–B3 koşu kanıtı](../architecture/matmul.md)

**B7 Linux ölçümleri tamamlandı.** [B4](../architecture/reduce.md) ve [B5](../architecture/weighted.md) Linux koşularını regresyon testi olarak koru. Fiziksel B5 kabulü A11 profillerini bekliyor.

## Bileşenler

- [x] **B1 · Tensor abstraction** — CPU üzerinde satır öncelikli F32, 1–4 eksen, shape, stride ve taşma kontrolleri sınandı.
- [x] **B1 · Memory pool** — Tahsis öncesi bütçe, tekrar kullanım ve iptal sonrası etkin rezervasyon doğrulandı.
- [x] **B2 · Execution graph** — `crates/coordinator` üç izinli adımı bağımlılıklarına göre sıralar. Döngü, eksik girdi, eski oturum, yinelenen adım ve geçersiz operatör reddedilir.
- [x] **B3 · Broadcast** — Merkez X[4,8] girdisini bir eşe QUIC ile iletir. B4'te dört eşe kadar genişletildi.
- [x] **B3 · Distributed matrix multiplication** — İki Linux worker W[8,7] matrisini 3 ve 4 sütuna böldü. Gather sonucu Y[4,7] için 28 değer doğrulandı. En büyük mutlak hata yaklaşık 7,21 × 10⁻⁸ oldu.
- [x] **B4 · Reduce** — Merkez, katkıları sabit rank sırasıyla birer kez topladı.
- [x] **B4 · All-Reduce** — 2, 3 ve 5 rank gruplarında her katılımcı toplamı doğruladı.
- [x] **B5 · Weighted partitioning** — Sentetik işlem ve ağ maliyetleri, bellek sınırı ve blok hizasıyla dilim seçimi doğrulandı.
- [ ] **B5 · Fiziksel kabul** — A11 cihaz ölçümleriyle eşit ve ağırlıklı planları karşılaştır.
- [x] **B6 · Node failure handling** — [Linux süreç testi](../../tests/fault-injection/README.md) dört aşamada kayıp, rezervasyon iadesi ve yeni planla kurtarmayı doğruladı.
- [x] **B7 · Collective benchmark** — [Linux loopback](../../benchmarks/collectives/README.md) serisinde üç işlem, iki yük ve üç grup boyutunda 3600 tur doğrulandı.
- [ ] **B7 · Fiziksel kabul** — A12 sonrasında aynı yükleri PC ve Android gruplarında ölç.

## B4 · İlk uygulama ve test sırası

1. **Sözleşme** — `proto/worker/v1` ve `crates/coordinator` içinde SUM, katılımcı listesi, ortak eksen sınırları ve işlem sırasını tanımla. Desteklemeyen worker'ı hazırlıktan önce ele. B3'ün iki rank'lı grafiğini çalışır tut.
2. **Yerel referans** — B3 ile aynı seed 42, X[4,8] ve W[8,7] verisini kullan. K eksenini iki rank için [0,4) ve [4,8) olarak ayır. Her rank kendi X sütunları ile W satırlarını çarpar. Her katkı [4,7] boyutundadır.
3. **Reduce** — `crates/collectives` katkıları varış sırasından bağımsız olarak sabit rank sırasıyla F32 toplar. Yerel katkıyı bir kez ekle. Tüm parçalar gelmeden sonuç yayımlama.
4. **All-Reduce** — Merkez toplamı her eşe dağıtır. Her rank aynı sonucu doğrular. C2 tüm katılımcıların geçerli raporlarını bekler.
5. **Taşıma ve hata** — `crates/transport` içinde run_id, epoch, adım, rank, dtype, şekil, parça sırası ve byte sayısını doğrula. Büyük tensorları sınırlı parçalara ayır. Eksik, çakışan, yinelenen veya geç katkıyı sınayan testler ekle.

**B4 kabulü** — 2, 3 ve 5 Linux rank ile gerçek gRPC ve QUIC süreç testleri geçmeli. K=8 için önerilen dilim genişlikleri sırasıyla 4+4, 3+3+2 ve 2+2+2+1. Sabit küçük örnekte her çıkış bağımsız F64 referansa göre `abs(y-ref) <= 1e-5 + 1e-5 * abs(ref)` koşulunu sağlamalı. NaN/Inf reddedilmeli. Her koşuda plan özeti, rank dilimleri, en büyük hata, tepe ve kalan rezervasyon kaydedilmeli.

## B5–B7 · Planlama ve ölçüm

| İş | Bağımlılık | Kabul ölçütü |
|---|---|---|
| B5 · `crates/scheduler` | B4, fiziksel seçim için A11 | Önce sentetik eşit ve asimetrik profiller, sonra gerçek cihazlarla ölç. En yavaş rank'ın bitiş süresini azaltmayı hedefle. Her eleman tam bir kez atanmalı. Belleğe veya blok hizasına uymayan grup gerekçeyle elenmeli. Eşit bölmeyle sonucu karşılaştır. |
| B6 · `tests/fault-injection` | B4 | Hazırlık, matmul, Reduce ve son dağıtımda birer kopma yarat. Tek terminal kayıt oluşmalı. Eski paketler yeni plana girmemeli. Etkin rezervasyon başlangıç değerine dönmeli. |
| B7 · `benchmarks/collectives` | B4–B6, fiziksel seri için A12 | PC loopback, PC + bir Android ve uygun çoklu gruplarda aynı yükleri çalıştır. İşlem başına p50/p95/p99, taşınan byte, hata paydası ve tepe bellek raporla. U8 ağ deneyini referans olarak ayrı tut. |

**Regresyon** — Depo kökünde `cargo test --locked -p infer-coordinator -p infer-collectives -p infer-cpu -p infer-tensor -p infer-transport` ve `tests/integration/c2-restart.sh --matmul` B1–B3'ü denetler. B4 için `tests/integration/c2-restart.sh --sum`, B5 için `tests/integration/c2-restart.sh --weighted` ve B6 için `tests/integration/c2-restart.sh --faults` çalıştır.
