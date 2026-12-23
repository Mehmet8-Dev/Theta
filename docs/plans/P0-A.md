# P0-A · Temel altyapı

[Ana plan](../MVP.md) · [A1–A9 teknik işleri](../P0.md) · [K01–K11 kabul kayıtları](../acceptance.md)

**Hedef** — PC, üç telefon ve bir tablet aynı kümede güvenli biçimde çalışabilmeli. Operatör kaynak sınırlarını görebilmeli, koşuyu durdurabilmeli ve cihaz kaybından sonra yeni bir grupla başlayabilmeli.

## Bileşenler

- [x] **Rust C2 Server** — `apps/c2-server` liderliği, planı ve koşu geçmişini yönetir. C2 çökünce yeni lider yarım işi Interrupted olarak kapatır. K08 Linux testinde doğrulandı.
- [x] **Rust Worker** — `crates/worker` ve `apps/worker-daemon` kayıt, heartbeat, hazırlık ve iptali yürütür. K04–K06 Linux süreçlerinde geçti.
- [ ] **Flutter Android uygulaması** — ARM64 debug APK ve widget testi hazır. A10'da ekran kilidi, şarj koşulu ve süreç ölümü fiziksel cihazda sınanacak.
- [x] **React Dashboard** — `apps/dashboard` için oturum, CSRF, SSE, sayfa yenileme ve koşu geçmişi Chromium ile doğrulandı. İki worker seçilerek matris çarpımı başlatılabiliyor.
- [ ] **mDNS discovery** — İlan ve tarama kodu hazır. A10'da aynı LAN üzerindeki Android cihaz daveti bulmalı. Sahte ilan üyelik sağlamamalı.
- [ ] **mTLS pairing** — PC eşleştirme, yenileme ve iptal testleri geçti. Android Keystore ve QR ile K03 fiziksel doğrulaması bekliyor.
- [x] **gRPC control plane** — Register ve Heartbeat üzerinden Prepare, Start ve Cancel işlenir. Eski oturum, epoch ve yinelenen komutlar Linux testlerinde sınandı.
- [x] **QUIC data plane** — U8 ağ deneyi ve iki Linux worker arasında F32 aktarımı doğrulandı. Fiziksel ağ maliyeti A12'de ölçülecek.
- [x] **PostgreSQL** — Plan, üyeler ve doğrulama özeti kalıcıdır. Kesinti ve yeniden başlatma senaryoları geçti.
- [ ] **SQLite** — Yerel tercihleri yeniden açma testi geçti. Android bellek ve şarj tercihlerini SQLite'a bağla ve uygulamayı yeniden açarak doğrula.
- [x] **etcd coordination** — Tek üyeli kurulumda lease, lider devri ve kesinti testleri geçti. Çok sunuculu HA, P1 kapsamındadır.
- [ ] **Node benchmark** — A11'de her cihazın hesaplama ve bellek profilini üret. N0 yalnızca ağ yolu için yerel referanstır.
- [ ] **Canlı kaynak takibi** — Linux heartbeat ve panel hazır. Android pil, sıcaklık, şarj ve kullanılabilir bellek değişimlerini cihazla karşılaştır. Desteklenmeyen sensörleri bilinmiyor olarak göster.

## Kalan iş sırası

| İş | Ön koşul | Uygulama ve kabul kanıtı |
|---|---|---|
| A10 · Tek Android | PC C2, PC worker, [ARM64 uygulaması](../../apps/mobile/README.md) | QR okut, parmak izini doğrula, eşleş ve iptal et. Keystore anahtarını dışarı aktarma. Şarj kesintisi, ekran kilidi, ağ değişimi ve süreç ölümünde worker'ın plandan çıktığını göster. Yeniden başlatmada tercihler korunmalı. K03 ve K07 kayıtlarını güncelle. |
| A11 · Cihaz profilleri | B1, A10 | PC, üç telefon ve tablette aynı F32 şekilleriyle ısınma ve üç ölçüm serisi çalıştır. Cihaz takma adı, backend, dtype, şekil ve sürümle süreyi, kullanılabilir belleği, pili ve sıcaklığı kaydet. Eksik sensörün nedenini belirt. B5 bu profilleri kullanır. |
| A12 · Fiziksel küme | A10, dört mobil cihaz | [N1–N5 matrisini](../research/wifi6.md) gerçek bağlantı türleriyle çalıştır. Bir eş kopunca koşu başarısız olmalı. Kalanlarla yeni kimlikte koşu tamamlanmalı. Ham CSV'den raporu yeniden üret, K10–K11 ve [ADR-05](../adr/README.md) kararını güncelle. |

**Kapanış** — K01–K11 sonuçları ve A11 profilleri aynı sürüme bağlanır. Geçici test veritabanı ve Linux loopback testleri fiziksel mobil kabulün yerini tutmaz.
