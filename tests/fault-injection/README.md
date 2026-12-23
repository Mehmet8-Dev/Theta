# P0-B6 · Worker kaybı ve yeniden çalışma

[Hesaplama planı](../../docs/plans/P0-B.md) · [All-Reduce](../../docs/architecture/reduce.md) · [Süreç testi](collectives.py)

Depo kökünden Docker çalışırken `tests/integration/c2-restart.sh --faults` komutunu çalıştır. Betik geçici PostgreSQL ve etcd servisleri, bir C2 ve ayrı sertifikalara sahip üç Linux worker kullanır. Yalnızca testin başlattığı worker süreçlerini sonlandırır.

## Kopma noktaları

Worker'ın `fault-injection` özelliği varsayılan olarak kapalıdır. Test derlemesinde yerel `THETA_TEST_PAUSE` değişkeni tek bir duraklama noktası seçer. Test işareti görür görmez ilgili sürece SIGKILL gönderir. Bu mekanizmayı gRPC veya Dashboard üzerinden tetikleyen bir komut yoktur.

| Aşama | Rank | İşaretin konumu |
|---|---:|---|
| Hazırlık | 0 | QUIC tamponu ayrıldıktan sonra, Ready raporu gönderilmeden önce |
| Matmul | 0 | Yerel X ve W dilimleri hazırken, GGML çağrısından hemen önce |
| Reduce | 0 | İlk uzak katkı alındıktan sonra, ikinci katkı okunmadan önce |
| Son dağıtım | 2 | Y alındıktan sonra, F64 kontrolü ve alındı onayından önce |

## Kabul sonuçları

Dört kopmada da C2 ilk hatayı sakladı ve tüm koşuyu durdurdu. Kısmi rank sonuçları temizlendi. Hayatta kalan iki worker'ın her birinde QUIC havuzunun kullanılabilir kapasitesi 256 MiB başlangıç değerine döndü ve etkin tensor rezervasyonu 0 B oldu. Sonlandırılan süreçten bellek raporu alınamaz. Yeniden başlatılan worker aynı kimlikle yeni bir oturum açtı.

Dört eski Start isteği yeni plan hazırlanırken tekrar reddedildi. Beşinci koşu aynı üç kimlikle tamamlandı ve üç rank aynı SHA-256 özetini bildirdi. PostgreSQL'de dört Failed, bir Completed ve 15 katılımcı kaydı doğrulandı. U8 ölçüm tablosuna kayıt eklenmedi.

Ek olarak `cargo test --locked -p c2-server -p infer-transport` eski oturum, rank, koşu ve epoch verilerini, geç sonuçları ve süre aşımını sınar. QUIC testinde eski başlıkları taşıyan katkılar reddedildikten sonra geçerli katkı okunur.

Kapsam tek PC üzerinde Linux süreçleridir. Test, yerel GGML çekirdeğinin ortasında kesme, fiziksel Wi-Fi kaybı veya mevcut grafiği daha az rank ile sürdürme garantisi vermez. Kurtarma yeni bir plan gerektirir.
