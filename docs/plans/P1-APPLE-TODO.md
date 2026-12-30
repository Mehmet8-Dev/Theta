# Theta Apple geliştirme ve kabul listesi

Bu liste P1-APPLE planının kod durumunu ve açık kabul koşullarını izler. Fiziksel kayıtları ve model dosyalarını depo dışında tut. Mac modeli ve SoC, macOS build’i, SDK, Theta commit’i, GGUF SHA-256, komut satırı ve kullanılan TCP adresleri her kayda eşlik etsin.

| Aşama | Kullanılabilir yol | Açık işler |
| --- | --- | --- |
| AP1 | Metal aileleri, çalışma kümesi önerisi, Core ML aygıtları, IPv4 rota türü ve iki uçta Verbs port durumu | [ ] Ethernet, Thunderbolt IP ve Thunderbolt RDMA raporlarını aynı iki Mac’te kaydet |
| AP2 | `metal:0` ile wgpu’nun Metal HAL’i üzerinden dense ve paketli projeksiyonlar | [ ] Fiziksel Metal’de F32, Q8_0, Q5_0, Q4_K ve Q6_K referans karşılaştırmalarını tamamla. Metal 4 ML komut yolunu ayrıca geliştir ve doğrula |
| AP3 | Uygun paketli şekillerde kalıcı Metal decoder ve KV sayfaları, genel projeksiyon yolu | [ ] Kalıcı yolun dense şekil kapsamını genişlet. Tek Mac’te EOS, iptal, eşzamanlı istekler ve bellek sınırını doğrula |
| AP4 | SSH yaşam döngüsü, rank başına ağırlık parçası, bağlanmış IPv4 ve mTLS | [ ] İki Mac’te pipeline ve FFN/SUM çalıştır. C2 üyelik akışından model stage’i başlatmayı bağla |
| AP5 | `MatrixLink` içinde TCP kontrolü, FP32 yan taşıyıcı, kredi ve token onayı, taklit Verbs ile sıralı yıldız SUM ve kısa alım testleri | [ ] Aynı sınırları fiziksel Verbs sağlayıcısında doğrula |
| AP6 | macOS Verbs, iki rank, UC SEND/RECV, cihaz sınırı ve iki yönlü açılış kontrolü | [ ] Gerçek port ve QP tamamlanmalarını, mesaj sınırını ve kısa alımı fiziksel kabloda doğrula |
| AP7 | İki ranklı pipeline’ın ileri kenarında Metal ve Verbs ortak tahsisi, tamamlanma ve uygulama kopya sayaçları | [ ] TX/RX aralığını GPU olaylarıyla ilişkilendir. Sürücü içi aktarımı fiziksel iz ile doğrula |
| AP8 | TCP yıldız ve halka, 3–4 Mac için kablo grafiğinden eş başına ara tamponlu RDMA, sabit rank 0, manuel rank sırası ve prefill/decode maliyet seçimi | [ ] Fiziksel TCP ve RDMA topolojilerini kaydet. Eksik doğrudan kenar için açık aktarım hop’larını planlayıcıya ekle |
| AP9 | İsteğe bağlı TCP/mTLS kurtarması, yeni nesil ve kesinleşen token önekinden KV kurulumu | [ ] Yük aktarılırken kabloyu çıkar, eski tamamlanmaları ve güvenli yeniden başlatmayı gözle |
| AP10 | GGUF’dan sabit FFN paketi, Compute Plan kontrolü, yerel kabul kaydına bağlı ANE seçimi | [ ] Fiziksel ANE izini, doğruluk toleransını ve kazanımı aynı paket için doğrula |
| AP11 | Ayrı seri Core ML kuyruğu, sabit girdi ve çıktı tamponları, aktarım baytları | [ ] Bağımsız Metal ve ANE işlerinin örtüşmesini fiziksel izde doğrula. Tam katman ve sıra başına MLState’i FFN kabulünden sonra değerlendir |
| AP12 | arm64 paketleme işi, aygıt raporu ve geri dönüş seçenekleri | [ ] macOS arm64 arşivini yerel olarak kurup çalıştır. Tek Mac, çift Mac TCP, ara tamponlu ve ortak tamponlu RDMA ile ANE açık/kapalı kabul kayıtlarını ayır |

## Fiziksel kurulum

1. Her Mac’te `./theta model apple --peer PEER_IPV4 --rdma-port rdma_en2` raporunu kaydet. `--helper` ile `theta-ane` yolu verilebilir. Konfigürasyonda her kabloya numara ver ve iki uçtaki Mac, arayüz ve Verbs portunu birlikte kaydet. Yönetim IPv4’ü ile doğrudan Verbs portu ayrı ayarlardır. Verbs için macOS 26.2 veya sonrası, Thunderbolt 5 ve portun IPv4 eşlemeli GID’si gerekir. [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
2. İlk çift Mac çalıştırmasında `--backends metal:0 --mac USER@HOST --mac-stage /ABSOLUTE/PATH/model/stage --hub HUB_IPV4 --mac-ip PEER_IPV4 --transport tcp` kullan. Pipeline kabulünden sonra `--tensor --tensor-sync ffn` ile aynı model parçası ve çıktı sözleşmesini doğrula.
3. Güvenilen doğrudan kabloda `--transport tb-rdma --rdma-port LOCAL_PORT --rdma-port PEER_PORT` ile ara tamponlu yolu doğrula. Ortak tamponlu ileri kenar için `--rdma-direct --window 1` ekle. Geri kenar ve token onayı TCP/mTLS kullanır. `rdma_observations` kaydındaki adım, tahsis, aralık, tamamlanma ve uygulama kopya sayaçlarını GPU iziyle eşleştir. Ham Verbs yükü için gizlilik gereken kurulumlar TCP/mTLS kullanır.
   Üç veya dört Mac’te her kabloyu `--rdma-edge 0:rdma_en2,1:rdma_en3` biçiminde ver. Pipeline için `--mac-topology ring`, FFN yıldızı için `--tensor --tensor-sync ffn --optimize --pin-workers 0,1,2` kullan. Dördüncü Mac için rank 3’ü de sabitle. Halka sıralı rank çiftleri ve son rank ile rank 0 arasında, yıldız her işçi ile rank 0 arasında birer ayrı kablo ister.
4. Kablo kesintisi denemesinde `--rdma-tcp-recovery` ile kesinleşmiş önekten yeniden kurulum kaydını al. Operatör geri dönüşünde `--transport tcp` ile başlat ve RDMA bayraklarını çıkar. Varsayılan taşıma TCP/mTLS’dir.
5. `./theta model prepare-ane MODEL.gguf BUNDLE --layer N` ile paketi üret. Fiziksel iz almak için `--ane-bundle BUNDLE` kullan. İz, doğruluk ve kazanım kabulünden sonra yerel JSON kaydına `bundle_sha256` (manifest dosyasının SHA-256 özeti), `hardware` (`sysctl -n hw.model`), `os_build` (`sw_vers -buildVersion`), `layers`, `observed_device` (`ane`), `accuracy_passed` ve `gain_passed` alanlarını yaz. `--ane required --ane-bundle BUNDLE --ane-evidence RECORD` bu profili ister. `--ane auto` Metal’e geri dönebilir. `--ane off` ile Metal temelini çalıştır. Fiziksel izi kayıtla birlikte depo dışında sakla.
