# Theta Apple geliştirme ve kabul listesi

Bu liste P1-APPLE planının kod durumunu ve açık kabul koşullarını izler. Fiziksel kayıtları ve model dosyalarını depo dışında tut. Mac modeli ve SoC, macOS build’i, SDK, Theta commit’i, GGUF SHA-256, komut satırı ve kullanılan TCP adresleri her kayda eşlik etsin.

| Aşama | Kullanılabilir yol | Açık işler |
| --- | --- | --- |
| AP1 | Metal aileleri, çalışma kümesi önerisi, Core ML aygıtları, köprü üyeleri, IPv4 rota türü ve iki uçta Verbs port durumu | [ ] Ethernet, Thunderbolt IP ve Thunderbolt RDMA raporlarını aynı iki Mac’te kaydet |
| AP2 | `metal:0` ile dense ve paketli projeksiyonlar. Sabit FFN dilimi için açık seçimli Metal 4 ML komut kuyruğu, giriş/çıkış tensörleri ve tamamlanma denetimi | [ ] Fiziksel Metal’de F32, F16, Q8_0, Q5_0, Q4_K ve Q6_K referans karşılaştırmalarını ve Metal 4 FFN izini doğrula |
| AP3 | Kalıcı decoder, KV sayfaları ve uygun vocabulary head’de GPU greedy seçimi. Çok dilimli F32 ve F16’dan F32’ye dönüştürülen QKV, attention çıkışı ve FFN ağırlıkları cihazda kalır | [ ] Fiziksel Metal’de çok dilimli çıktıyı CPU ile karşılaştır. Tek Mac’te EOS, iptal, eşzamanlı istekler ve bellek sınırını doğrula |
| AP4 | SSH ve C2 rank yaşam döngüsü, oturuma bağlı dosya aktarımı, rank başına bütçe ve ağırlık doğrulaması, bağlanmış IPv4 ve mTLS. C2 ayrıca açık seçimli Verbs taşımasını başlatır | [ ] İki fiziksel Mac’te C2 üzerinden Metal pipeline ve FFN/SUM çalıştır. Ethernet, Thunderbolt IP ve Verbs kayıtlarını ayrı tut |
| AP5 | `MatrixLink` içinde TCP kontrolü, FP32 yan taşıyıcı, kredi ve token onayı, taklit Verbs ile sıralı yıldız SUM ve kısa alım testleri | [ ] Aynı sınırları fiziksel Verbs sağlayıcısında doğrula |
| AP6 | macOS Verbs, iki rank, UC SEND/RECV, cihaz sınırı ve iki yönlü açılış kontrolü | [ ] Gerçek port ve QP tamamlanmalarını, mesaj sınırını ve kısa alımı fiziksel kabloda doğrula |
| AP7 | İki ranklı pipeline’ın ileri kenarında Metal ve Verbs ortak tahsisi, tahsis ve tamamlanma sırası denetimi, uygulama kopya sayaçları | [ ] Uygulama kayıtlarını Metal ve Verbs fiziksel iziyle eşleştir. Sürücü içi aktarımı fiziksel iz ile doğrula |
| AP8 | TCP ve ara tamponlu RDMA üzerinden yıldız FFN ve halka veya rank 0 aktarmalı yıldız pipeline. Sabit rank 0, manuel rank sırası ve prefill/decode maliyet seçimi | [ ] 3–4 Mac’te her kablo ve aktarım hop’unu fiziksel olarak doğrula |
| AP9 | İsteğe bağlı TCP/mTLS kurtarması, yeni nesil ve kesinleşen token önekinden KV kurulumu | [ ] Yük aktarılırken kabloyu çıkar, eski tamamlanmaları ve güvenli yeniden başlatmayı gözle |
| AP10 | GGUF’dan sabit FFN paketi, Compute Plan kontrolü, yerel kabul kaydına bağlı ANE seçimi | [ ] Fiziksel ANE izini, doğruluk toleransını ve kazanımı aynı paket için doğrula |
| AP11 | Bağımsız Metal ve ANE işleri için ayrı kuyruklar, tam Llama katmanı paketi, sıra ve katman başına Core ML KV durumu, sabit girdi/çıktı tamponları ve aktarım sayaçları | [ ] Fiziksel Core ML’de tam katmanın CPU toleransını ve durum yalıtımını doğrula. Instruments’ta Metal–ANE örtüşmesini, yerleşimi ve iptal sonrası durum temizliğini kaydet |
| AP12 | arm64 paketleme işi, aygıt raporu ve geri dönüş seçenekleri | [ ] macOS arm64 arşivini yerel olarak kurup çalıştır. Tek Mac, çift Mac TCP, ara tamponlu ve ortak tamponlu RDMA ile ANE açık/kapalı kabul kayıtlarını ayır |

## AP11 tam katman doğrulaması

Tam katman paketi seçilen katmanların RMSNorm, RoPE, gruplu attention, residual ve SwiGLU işlemlerini içerir. KV durumu katman ve sıra başına ayrılır. Durum aynı sıra için konum sırasıyla güncellenir ve sıra EOS veya token sınırına ulaştığında serbest bırakılır. Bütçe, paketin `--state-sequences` ile ilan ettiği tüm KV durumlarını hesaba katar. Tam katman modu kesinleşmiş konumları kullanır. [Core ML durumlu modeller](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html)

```sh
./theta model prepare-ane MODEL.gguf BUNDLE --full-layer --layer 1 --context 512 --state-sequences 4
./theta model run MODEL.gguf --backends metal:0 --context 512 --ane-bundle BUNDLE --window 4 --also "Bağımsız ikinci istek"
```

Karma iz için en az bir diğer katmanı Metal’de bırak. `metal_ane_host_overlap_windows` host tarafında kesişen işlem aralıklarını sayar. `ane_bridge` giriş, çıkış ve yardımcıdaki yeniden paketleme baytlarını raporlar. Fiziksel örtüşmenin ve ANE yerleşiminin kabulü Instruments izine bağlıdır. Zorunlu ANE seçimi için AP10’daki kabul kaydını bu tam katman paketiyle eşleştir.

Linux’ta Core ML paket sözleşmesi, sıralı durum bağımlılıkları ve Metal kuyruğunun bağımsız ilerleyişi doğrulandı. Native Core ML sayısal testi ve fiziksel Instruments kaydı Apple Silicon’da çalıştırılacak.

## AP3 doğrulaması

Radeon/Vulkan üzerinde farklı dilim sınırları kullanan gate ve up ağırlıkları dahil çok dilimli decoder, bitişik ağırlıklı decoder ile aynı toleransta aktivasyon ve aynı greedy tokenları üretti. F32 ve F16 GGUF çalıştırmalarında CPU tokenlarıyla eşleşme, kalıcı decoder kullanımı ve istek sonunda KV sayfalarının serbest kalması doğrulandı. macOS ARM64 çapraz kontrolü geçti.

## C2 üzerinden rank başlatma

Apple Silicon worker’da paket içindeki `Theta.command` programını başlat. Elle başlatılan worker için `THETA_MODEL_STAGE` kurulu `model/stage` dosyasının mutlak yolunu göstermeli. `WORKER_LIMIT_MIB` ve `WORKER_RESERVE_MIB` ile ilan edilen bellek bütçesini ayarla. C2’de `nodes` çıktısında worker’ın `Ready`, `model-stage-v1` ve seçilen backend ile listelendiğini doğrula.

```sh
./theta model run MODEL.gguf --backends metal:0 --transport tcp \
  --hub HUB_IPV4 --mac-ip WORKER_IPV4 --c2-worker NODE_ID \
  --c2-ssh USER@C2_HOST --c2-data /ABSOLUTE/PATH/TO/C2/var
```

Koordinatör C2 ile aynı makinedeyse yerel C2 veri dizinini kullan ve `--c2-ssh` seçeneğini çıkar. SSH kullanıldığında anahtar doğrulaması C2 operatör bağlantısında zorunludur. Worker, kendi shard ve geçici rank kimliğini kayıtlı C2 oturumu üzerinden indirir. C2, tüm rank’lar hazır olduğunda stage’leri başlatır. Model trafiği, seçilen IPv4 adreslerine bağlı TCP/mTLS üzerinden akar. FFN/SUM için iki rank kullan ve `--tensor --tensor-sync ffn` ekle.

Linux CPU doğrulamasında iki ranklı pipeline ve FFN/SUM aynı beklenen tokenları üretti. Hatalı plan özeti reddedildi ve geçici rank dosyaları temizlendi.

### C2 ile Thunderbolt RDMA

Her iki Mac’te macOS 26.2 veya sonrası, Thunderbolt 5 kablosu ve etkin Verbs portları gerekir. Worker’ın C2 envanterinde `model-stage-rdma-v1` ile göründüğünü doğrula. İki rank için yukarıdaki C2 komutunda `--transport tcp` yerine `--transport tb-rdma --rdma-port LOCAL_PORT --rdma-port WORKER_PORT` kullan. Üç veya dört ranklı pipeline için kabloları `--rdma-edge` ile tanımla. Varsayılan yıldız rank 0 üzerinden aktarır. `--mac-topology ring` için doğrudan halka kabloları gerekir.

C2 worker, doğrulanmış planındaki yerel Verbs portlarını shard indirmeden önce denetler. Stage’ler eşler arası Verbs yoklamasından sonra hazır sayılır. C2 üyelik ve dosya aktarımını mTLS üzerinden, model stage’leri ise kredi ve token onaylarını kendi TCP/mTLS kanallarından yürütür. C2 ile başlatılan iki rankta `--tensor --tensor-sync ffn` ara tamponlu FFN/SUM’u, `--rdma-direct --window 1` ise pipeline’ın ortak tamponlu ileri kenarını seçer.

Linux C2 entegrasyon testi, desteklenmeyen worker’ın RDMA planını stage başlamadan reddettiğini doğruladı. Taklit Verbs yıldız testi aktarım sırasını ve token onayını doğruladı. Stage ve worker için macOS ARM64 çapraz kontrolü geçti.

- [ ] İki fiziksel Mac’te C2 ile TCP referansı, ara tamponlu RDMA pipeline ve FFN/SUM çıktılarının eşleştiğini doğrula. Her rank’ın `data_transport` alanında `tb-rdma-staged` ve aktarımda sıfırdan büyük Verbs tamamlanma sayaçları kaydet.
- [ ] Ortak tamponlu ileri kenarda `tb-rdma-direct`, `rdma_gpu` ve `rdma_observations` kayıtlarını eşleştir. Kablo kesintisinde `--rdma-tcp-recovery` ile yeni C2 çalışmasının kesinleşmiş önekten devam ettiğini doğrula.

## Fiziksel kurulum

Metal 4 FFN için macOS 26 ve `metal-package-builder` içeren Xcode Metal araçlarıyla `./theta model prepare-metal4-ml MODEL.gguf BUNDLE --layer N` çalıştır. Yerel stage’i `--backends metal:0 --metal4-ml-bundle BUNDLE` ile aç. `metal4_ml_admitted` ve `metal4_ml_bridge` komut yolunu ve uygulama sınırındaki aktarımı raporlar. Fabrika ve aile raporu ile gerçek çalışma aygıtını Instruments izinde karşılaştır. [Apple Metal 4 ML komut yolu](https://developer.apple.com/documentation/metal/running-a-machine-learning-model-on-the-gpu-timeline)

1. Her Mac’te `./theta model apple --peer PEER_IPV4 --rdma-port rdma_en2` raporunu kaydet. `--helper` ile `theta-ane` yolu verilebilir. Konfigürasyonda her kabloya numara ver ve iki uçtaki Mac, arayüz ve Verbs portunu birlikte kaydet. Yönetim IPv4’ü ile doğrudan Verbs portu ayrı ayarlardır. Verbs için macOS 26.2 veya sonrası, Thunderbolt 5 ve portun IPv4 eşlemeli GID’si gerekir. [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
2. İlk çift Mac çalıştırmasında `--backends metal:0 --mac USER@HOST --mac-stage /ABSOLUTE/PATH/model/stage --hub HUB_IPV4 --mac-ip PEER_IPV4 --transport tcp` kullan. Pipeline kabulünden sonra `--tensor --tensor-sync ffn` ile aynı model parçası ve çıktı sözleşmesini doğrula.
3. Güvenilen doğrudan kabloda `--transport tb-rdma --rdma-port LOCAL_PORT --rdma-port PEER_PORT` ile ara tamponlu yolu doğrula. Ortak tamponlu ileri kenar için `--rdma-direct --window 1` ekle. Geri kenar ve token onayı TCP/mTLS kullanır. `rdma_gpu` ve `rdma_observations` alanlarındaki yerel adımı, tahsisi, aralığı, tamamlanma sırasını ve uygulama kopya sayaçlarını GPU iziyle eşleştir. Ham Verbs yükü için gizlilik gereken kurulumlar TCP/mTLS kullanır.
   Üç veya dört Mac’te her kabloyu `--rdma-edge 0:rdma_en2,1:rdma_en3` biçiminde ver. Doğrudan pipeline için `--mac-topology ring` kullan. İşçiler arasında kablo yoksa `--mac-topology star` ile rank 0 üzerinden aktar ve `pipeline_relays` kaydını kontrol et. FFN yıldızı için `--tensor --tensor-sync ffn --optimize --pin-workers 0,1,2` kullan. Dördüncü Mac için rank 3’ü de sabitle. Halka sıralı rank çiftleri ve son rank ile rank 0 arasında, yıldız her işçi ile rank 0 arasında birer ayrı kablo ister.
4. Kablo kesintisi denemesinde `--rdma-tcp-recovery` ile kesinleşmiş önekten yeniden kurulum kaydını al. Operatör geri dönüşünde `--transport tcp` ile başlat ve RDMA bayraklarını çıkar. Varsayılan taşıma TCP/mTLS’dir.
5. `./theta model prepare-ane MODEL.gguf BUNDLE --layer N` ile paketi üret. Fiziksel iz almak için `--ane-bundle BUNDLE` kullan. İz, doğruluk ve kazanım kabulünden sonra yerel JSON kaydına `bundle_sha256` (manifest dosyasının SHA-256 özeti), `hardware` (`sysctl -n hw.model`), `os_build` (`sw_vers -buildVersion`), `layers`, `observed_device` (`ane`), `accuracy_passed` ve `gain_passed` alanlarını yaz. `trace_file` kayıt dizinine göre Instruments `.trace` yolu, `trace_sha256` ise `./theta model apple --trace-digest RUN.trace` çıktısındaki özettir. `--ane required --ane-bundle BUNDLE --ane-evidence RECORD` bu profili ister. `--ane auto` Metal’e geri dönebilir. `--ane off` ile Metal temelini çalıştır. Fiziksel izi kayıtla birlikte depo dışında sakla.
