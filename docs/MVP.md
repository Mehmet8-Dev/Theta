# Θ Theta · MVP geliştirme planı

**P0 açık. Sıradaki geliştirme B4 — Reduce ve All-Reduce.** B1–B3 aynı PC'de doğrulandı. Fiziksel Android kabulü ve modelden yanıt üretimi açık.

Hedef, PC veya Android istemcisinden gelen bir metin isteğini PC ve en az bir Android worker üzerinde bölünmüş tek bir GGUF modeliyle işleyip yanıtı akış halinde iletmek. Küme üç telefon ve bir tableti tanıyabilmeli. Her koşuda kullanılacak cihazları bellek, model geometrisi ve ölçülen iletişim maliyeti belirler.

## Dört çalışma planı

| Plan | Kapsam | Güncel durum | Sonraki kanıt |
|---|---:|---|---|
| [P0-A · Temel altyapı](plans/P0-A.md) | 13 başlık | Linux servisleri ve web paneli doğrulandı. Android ARM64 paketi hazır. | A10–A12 fiziksel kabul, cihaz profilleri ve Wi-Fi raporu |
| [P0-B · Dağıtık hesaplama motoru](plans/P0-B.md) | 10 başlık | B1–B3 geçti. İki Linux worker bir matris çarpımını paylaştı. | B4'te 2, 3 ve 5 rank ile ortak katkıların doğru toplanması |
| [P0-C · AI inference](plans/P0-C.md) | 9 başlık | Model çalıştırma planlandı. | C1'de tek GGUF için yerel logits ve tokenizer referansı |
| [P1 · İleri seviye](plans/P1.md) | 10 başlık | P0 sonrasına ayrıldı. | B7 ve C7 ölçümlerine göre deney seçimi |

İşaretli maddeler yalnızca yanlarında belirtilen ortam ve kapsamda doğrulandı. Açık maddeler kısmen uygulanmış olabilir. Başlık sayıları iş yükünü veya tamamlanma yüzdesini göstermez.

## Geliştirme sırası

1. **Şimdi** — B4'te K eksenini böl ve SUM sonucunu her katılımcıya ulaştır. [B3 koşusunu](architecture/matmul.md) regresyon testi olarak koru.
2. **Paralel çalışmalar** — Fiziksel cihazlar hazır olduğunda A10–A12'yi yürüt. Bu sırada B5 sentetik profillerle, C1–C2 yerel CPU üzerinde ilerleyebilir.
3. **Dağıtık motor** — B5 yerleşimini A11 profilleriyle doğrula. B6 arıza testlerini ve B7 çoklu cihaz ölçümlerini tamamla.
4. **Model ve istemci** — C3'te ağırlıkları yerleştir. C4–C5'te ortak token üretimini, C6'da PC ve Android istemcilerini, C7'de karşılaştırmayı doğrula.

## P0 kapanış koşulları

- [ ] [K01–K11](acceptance.md) ile A11 cihaz profilleri aynı sürümde yeniden üretilebiliyor.
- [ ] B4–B7 için sayısal doğruluk, iptal, arıza ve maliyet raporları mevcut.
- [ ] PC ve telefon istemcilerinden ayrı ayrı gönderilen isteklerde en az iki fiziksel cihaz ortak hesap yapıyor.
- [ ] Yerel ve dağıtık yanıtların doğruluğu ile akış, iptal ve kontrollü worker kaybı sınandı.
- [ ] C7 raporu hız ve kapasite sonuçlarını ayrı gösteriyor. Hız artışı kapanış şartı değil. Ölçümler hız avantajı göstermiyorsa PC yolu varsayılan kalır.

## Teknik belgeler

[Altyapı iş listesi](P0.md) · [Kabul ve arıza testleri](acceptance.md) · [GGML ve model tasarımı](architecture/runtime.md) · [Protokol](protocol/v1.md) · [Wi-Fi deneyleri](research/wifi6.md) · [Mimari kararlar](adr/README.md)
