# Θ Theta · MVP geliştirme planı

**P0 açık. C5 dağıtık metin üretimi Linux üzerinde doğrulandı. Sırada C6 var.** B1–B7 aynı PC'de doğrulandı. Fiziksel Android testleri ertelendi. İstemciye yanıt akışı açık.

Hedef, PC veya Android istemcisinden gelen bir metin isteğini PC ve en az bir Android worker üzerinde bölünmüş tek bir GGUF modeliyle işleyip yanıtı akış halinde iletmek. Küme üç telefon ve bir tableti tanıyabilmeli. Her koşuda kullanılacak cihazları bellek, model geometrisi ve ölçülen iletişim maliyeti belirler.

## Dört çalışma planı

| Plan | Kapsam | Güncel durum | Sonraki kanıt |
|---|---:|---|---|
| [P0-A · Temel altyapı](plans/P0-A.md) | 13 başlık | Linux servisleri ve web paneli doğrulandı. Android ARM64 paketi hazır. | A10–A12 fiziksel kabul, cihaz profilleri ve Wi-Fi raporu |
| [P0-B · Dağıtık hesaplama motoru](plans/P0-B.md) | 12 başlık | [B6 kurtarma](../tests/fault-injection/README.md) ve [B7 Linux ölçümleri](../benchmarks/collectives/README.md) doğrulandı. | A11 ve B7 fiziksel kabulü |
| [P0-C · AI inference](plans/P0-C.md) | 14 başlık | [C2 yerel üretim](../benchmarks/inference/c2/README.md), [C3 yerleşimi](../benchmarks/inference/c3/README.md) ve [C4 ileri geçişi](../benchmarks/inference/c4/README.md) doğrulandı. | [C5](../benchmarks/inference/c5/README.md) geçti. C6 yanıt akışı ve API bekliyor. |
| [P1 · İleri seviye](plans/P1.md) | 10 başlık | P0 sonrasına ayrıldı. | B7 ve C7 ölçümlerine göre deney seçimi |

İşaretli maddeler yalnızca yanlarında belirtilen ortam ve kapsamda doğrulandı. Açık maddeler kısmen uygulanmış olabilir. Başlık sayıları iş yükünü veya tamamlanma yüzdesini göstermez.

## Geliştirme sırası

1. **Şimdi** — C6 için ortak üretimi istemciye bağla. Yanıt akışını ve iptali doğrula.
2. **Paralel çalışmalar** — Ertelenen A10–A12, B5/B7 ve C1.3/C1.5 fiziksel testleri P0 kabulünde açık kalır. NPU deneyi P1 kapsamında kalır.
3. **Dağıtık motor** — B5 yerleşimini A11 profilleriyle doğrula. B6 arıza testlerini koru ve B7 çoklu cihaz ölçümlerini tamamla.
4. **Model ve istemci** — C6'da PC ve Android istemcilerini, C7'de karşılaştırmayı doğrula.

## P0 kapanış koşulları

- [ ] [K01–K11](acceptance.md) ile A11 cihaz profilleri aynı sürümde yeniden üretilebiliyor.
- [ ] B4–B7 için sayısal doğruluk, iptal, arıza ve maliyet raporları mevcut.
- [ ] PC ve telefon istemcilerinden ayrı ayrı gönderilen isteklerde en az iki fiziksel cihaz ortak hesap yapıyor.
- [ ] Yerel ve dağıtık yanıtların doğruluğu ile akış, iptal ve kontrollü worker kaybı sınandı.
- [ ] C7 raporu hız ve kapasite sonuçlarını ayrı gösteriyor. Hız artışı kapanış şartı değil. Ölçümler hız avantajı göstermiyorsa PC yolu varsayılan kalır.

## Teknik belgeler

[Altyapı iş listesi](P0.md) · [Kabul ve arıza testleri](acceptance.md) · [GGML ve model tasarımı](architecture/runtime.md) · [Protokol](protocol/v1.md) · [Wi-Fi deneyleri](research/wifi6.md) · [Mimari kararlar](adr/README.md)
