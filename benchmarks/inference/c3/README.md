# P0-C3 · Model ağırlıklarının yerel dağıtımı

[Protokol](../../../proto/model/v1/README.md) · [Plan](../../../docs/plans/P0-C.md)

Depo kökünde C1 için indirilen Stories260K dosyasını kullan. Yeni kurulumda ilk iki satır modeli ve referansı hazırlar.

```sh
work=$(mktemp -d)
benchmarks/inference/c1/check.sh "$work"
benchmarks/inference/c3/check.sh "$work/model.gguf"
cargo test --locked -p infer-model-manager -p infer-protocol
```

Kalıcı bir önbellekle denemek için aşağıdaki komutu iki kez çalıştır. Her rank için sırasıyla ağırlık bütçesini bayt, isteğe bağlı göreli hesap maliyetini pozitif tam sayı olarak ver. Düşük maliyet daha hızlı rank anlamına gelir.

```sh
cargo run --locked -p infer-model-manager --example c3 -- "$work/model.gguf" "$work/cache" 800000:1 500000:2 500000:3
```

## Yerleşim ve aktarım

Üst süreç tam GGUF dosyasını açar. Rank 0 için giriş embedding’i, son normalizasyon ve sözlük projeksiyonu ayrılır. Her rank beş katmanın normalizasyonlarını alır. Planlayıcı dört KV grubunun geçerli tüm sıralı bölümlerini dener. Q/K/V satırlarını ve attention çıkış sütunlarını aynı gruba bağlar. Kalan bütçeyle B5, gate/up satırlarını ve down sütunlarını ortak FFN sınırlarına göre yerleştirir. Hesap maliyeti matris eleman sayısına dayalı bir tahmindir. Eşit süre tahmininde daha dengeli KV paylaşımı tercih edilir.

Her rank ayrı bir yerel süreçte kendi dosyalarını doğrular. Yalnız eksik parça indekslerini boru üzerinden ister. Üst süreç rank dışı istekleri reddeder. Alıcı doğrulanmış veriyi geçici dosyadan atomik olarak yayımlar. Sonraki çalıştırmada SHA-256 eşleşen dosyalar yeniden kullanılır. Bozuk dosya işlem hatasıdır. İlgili dosya kaldırılınca bir sonraki koşu eksik parçayı ister. Tüm rank işlemleri başarılı olunca manifest.pb yayımlanır.

| Rank | Manifest kaydı | İlk çalıştırmada ağırlık (B) | Tekrarda ağırlık (B) |
|---:|---:|---:|---:|
| 2 | 93 | 1.042.688 | 0 |
| 3 | 138 | 1.045.248 | 0 |
| 4 | 183 | 1.047.808 | 0 |

Ölçüm yalnız ağırlık baytlarını sayar. Manifest ve kontrol istekleri her koşuda iletilir. Bu modelde embedding ve sözlük projeksiyonunun içeriği aynıdır. Rank 0 bu veriyi bir kez alır. Mantıksal ağırlık bütçesi her iki tensörü ayrı sayar. KV, aktivasyon, geçici alan ve ağ bütçeleri C4 kapsamındadır.

Testler yerel süreçler ve dosya önbelleğiyle sınırlıdır. Üretim worker servislerine QUIC üzerinden dağıtım, fiziksel Android ve parçalarla ortak ileri geçiş henüz doğrulanmadı.
