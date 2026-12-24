# P0-C2 · Stories260K ile yerel metin üretimi

Depo kökünde [C1 gereksinimleri](../c1/README.md) ile çalıştır. İlk komut sabit GGUF dosyasını indirir, C1 ile C2 testlerini yürütür. Sonraki üretim çağrıları yerel modelle çevrimdışı çalışır.

```sh
work=$(mktemp -d)
benchmarks/inference/c2/check.sh "$work"
cargo run --release --locked -p infer-inference --example c2 -- "$work/model.gguf" "Once upon a time" 50
cargo run --release --locked -p infer-inference --example c2 -- "$work/model.gguf" "Once" 20 42 0.8
```

İlk örnek en yüksek logit değerini seçer. İkinci örnek 42 tohumu ve 0,8 sıcaklıkla tam sözlükten örnekler. Çıktı girdi metni ile devamını içerir. Durma nedeni, üretilen token sayısı, backend ve tepe KV rezervasyonu stderr'e yazılır. Varsayılan CPU'dur. Tek çağrı için THETA_BACKEND=cuda veya THETA_BACKEND=vulkan:0 seçilebilir. Bu küçük İngilizce hikâye modeli yalnızca doğruluk deneyi içindir.

## Bellek ve üretim

- GGUF sözlüğündeki normal parçalar birleşme puanı sırasıyla birleştirilir. Tanınmayan karakterler UTF-8 baytlarına ayrılır. Girdi başına bir BOS eklenir. Metindeki özel token adları normal metin olarak işlenir. EOS çıktıya eklenmez. Kesik UTF-8 dizileri görüntülenirken U+FFFD kullanılır.
- 4096 baytlık giriş kontrolünden sonra BOS, girdi ve yanıt toplamı 128 token ile sınırlıdır. Girdi tek başına sınırı aşarsa işlem reddedilir. Yanıt üretimi EOS, istenen uzunluk veya bağlam sınırında durur.
- KV rezervasyonu her konum için 5 katman × 2 tampon × 4 KV başlığı × 8 değer × 4 bayt = 1280 bayttır. Üst sınır 160 KiB. Bu bütçe yalnızca ana bellekteki F32 KV alanını kapsar. Ağırlıklar, aktivasyonlar ve GPU tamponları ayrıdır.
- İlk geçiş tüm girdiyi işler. Sonraki çağrılar yeni konumda tek token için K/V ekler. İptal katman ve token sınırlarında denetlenir. İstek bittiğinde veya hata döndüğünde rezervasyon havuza iade edilir. Havuz belleği yeniden kullanabilir. Otomatik CPU geçişinde tüm istek aynı tohumla yeniden başlar.
- Yerel örnek tek isteği tamamlayıp yazdırır. Worker'lara dağıtım ve istemci akışı C3–C6 kapsamındadır.

## Doğrulama

```sh
# Yalnız mevcut cihazların adlarını ekle. CPU her zaman sınanır.
benchmarks/inference/c2/check.sh "$work" cuda vulkan:0 vulkan:1
```

Model gerektiren test normal çalışma alanı testlerinden ayrı yürütülür. Boş metin, İngilizce, Türkçe ve emoji, tekrarlı boşluk ve özel token yazımı içeren beş girdide metin dönüşümü ve en fazla 16 greedy token tam CPU hesabıyla karşılaştırılır. İngilizce örneğin token kimlikleri ayrıca sabittir. Her adımda 512 logit, tam CPU hesabıyla C1 toleransında karşılaştırılır. Ayrıca sabit tohum, ilk çekilişte EOS, sıfır çıktı, bütçe yetersizliği, bağlam sınırı ve decode sırasında iptal sınanır. Fiziksel Android doğrulaması ertelendi.
