# Mimari karar kayıtları

Durumlar tasarım tercihlerini gösterir. Uygulama durumu [P0 listesinde](../P0.md) tutulur. Karar değişirse eski gerekçeyi koru ve onu değiştiren kaydı bağlantıla.

| Kimlik | Durum | Karar ve gerekçe | Bedel veya tekrar inceleme koşulu |
|---|---|---|---|
| ADR-01 | Kabul | Yalnızca AI inference. GGUF okuma, kuantizasyon ve çıkarım Theta’ya aittir. llama.cpp yalnızca kaynak okuma referansıdır. GGML bağları kaldırıldı. | Model grafiği ve sürüm uyumunu ekip üstlenir. İlk model R1'de sabitlenir. |
| ADR-02 | Kabul | Rust C2 ile PC worker ayrı süreçler. Android Flutter, Rust worker ile dar FFI üzerinden konuşur. React paneli C2 API'sini kullanır. | Android servis ömrü ve native paketleme fiziksel cihazda sınanır. |
| ADR-03 | Kabul | gRPC/Protobuf kontrol, kalıcı TCP bağlantıları tensor ve token verisi taşır. İkisi de mTLS kullanır. mDNS aday bulur. | İki kanalın kimlik bağları ve iptali birlikte test edilir. Her veri bağlantısı ayrı kontrol bağlantısıyla eşlenir. [TCP v2](../protocol/v1.md#3--veri-sözleşmesi) her iki uçta birlikte etkinleşir. |
| ADR-04 | Kabul | PostgreSQL kalıcı merkezi durum, SQLite yerel durum, etcd geçici üyelik ve liderlik içindir. | Tek PC ortak arıza noktasıdır. Bağımsız sunucular eklendiğinde gerçek HA planı açılır. |
| ADR-05 | N0 tamamlandı, N1–N5 bekliyor | İlk deney ağırlıklı tensor paralelliği ve PC merkezli reduce + broadcast. PC yerel referans kalır. Loopback tek başına mobil katılımcı seçimi için yeterli veri sağlamıyor. | [A9 verisi](../research/wifi6.md) ile katılımcı setini belirle. Gerçek hız kararını R4'te ver. |
| ADR-06 | İlk kurulum tercihi | PC worker dinler, mobil cihazlar bağlantıyı başlatır. Mobil cihazlar arasında doğrudan trafik gerekmez. | PC ağ maliyeti baskınsa alternatif collective topolojilerini aynı yükle ölç. |
| ADR-07 | C1 deneyi | [F32 projeksiyonlarını](../../benchmarks/inference/c1/backends.md) ortak arayüz üzerinden Theta CPU, CUDA PTX veya Vulkan WGSL yürütür. Varsayılan CPU. Bağımsız GPU çekirdekleri CUDA Toolkit kurmadan sürücü ve cihaz karşılaştırmasına izin verir. | Her projeksiyonun sonuçları ana belleğe döner. Ağırlıklar cihazda kalıcı olduğunda ve daha büyük modellerde seçim politikasını yeniden ölç. |
| ADR-08 | C3 yerel deney | [Stories260K yerleşimi](../../benchmarks/inference/c3/README.md) için GQA grupları bölünmez. FFN dilimleri B5 ile planlanır. Her rank doğrulanmış ağırlıkları içerik özetine göre saklar. | En fazla dört rank çalışır. C4 toplam bellek bütçesini ve katman doğruluğunu ayrıca denetler. |
| ADR-09 | C6 | C2 worker kayıtlarını, telemetriyi ve sonuçları doğrudan alır. React yalnızca worker yönetimini, Flutter cihaz katılımını yönetir. CLI istemcileri [ayrı yerel API](../../benchmarks/inference/c6/README.md) kullanır. Operatör oturumu üretim yetkisi vermez. | C6 yerel rank süreçleriyle sınandı. GGUF işlerini kayıtlı worker’lara yönlendirme ve kodlama ajanlarıyla uçtan uca kabul açık. |
