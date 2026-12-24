# P0-C4 · Stories260K üzerinde tensor paralelliği

[C3 yerleşimi](../c3/README.md) · [C2 referansı](../c2/README.md) · [P0-C planı](../../../docs/plans/P0-C.md)

## Deney

Depo kökünde Linux, Python 3, OpenSSL ve [C1 araçları](../c1/README.md) ile çalıştır. Model zaten hazırsa doğrudan check.py komutuna GGUF yolunu ver.

```sh
work=$(mktemp -d)
benchmarks/inference/c1/check.sh "$work"
python3 -B benchmarks/inference/c4/check.py "$work/model.gguf" > "$work/c4.jsonl"
python3 -B -m unittest discover -s benchmarks/inference/c4
```

C3 üst süreci model dosyasını okuyup ağırlıkları yerel dosya önbelleklerine yerleştirir. Ayrı referans süreci tam modelle tek CPU hesabı yapar. Her katılımcı kendi sürecinde yalnız atanmış ağırlıkları yükler. Manifest özeti, sıra, boyut ve ağırlık özetleri doğrulanır. Test her koşuda geçici sertifikalarla yeni bir loopback QUIC grubu kurar. Koşu kimliği manifest özetini, token dizisini ve sıralı sertifika parmak izlerini bağlar.

## Bir ileri geçiş

1. Rank 0 token gömmelerini bir kez yayımlar. Her rank aynı başlangıç aktivasyonuyla çalışır.
2. Her katmanda rank kendi Q/K/V başlıklarıyla RoPE ve nedensel GQA hesaplar. Bir KV başlığını iki sorgu başlığı paylaşır. Yerel attention çıktısı, çıkış projeksiyonunun karşılık gelen sütunlarıyla çarpılır.
3. Merkez katkıları rank sırasıyla toplar ve tüm eşlere dağıtır. Her rank ortak sonucu residual'a bir kez ekler.
4. Rank aynı ara aralığa ait gate ve up satırlarıyla SwiGLU uygular. Down sütunlarından gelen katkılar ikinci All-Reduce ile birleştirilir. Residual yine bir kez eklenir. Model bias içermez.
5. Beş katmandan sonra rank 0 son konum için normalizasyon ve sözlük projeksiyonu yapar. Son onaylar alınmadan logits yayımlanmaz. KV verisi yalnız bu ileri geçiş boyunca saklanır.

## Kabul

2, 3 ve 4 rank için 1, 4, 8 ve 128 token sınanır. Üçlü grupta farklı hesap maliyetleri kullanılır. Her rank'ın 10 ara çıktısı tam CPU referansıyla karşılaştırılır. Rank'ların kendi aralarındaki sonuçları bayt düzeyinde aynı olmalıdır. Merkezin 512 logits değeri ve ilk beş token sırası denetlenir. F32 toleransı C1 ile aynıdır, `abs(a-ref) <= 1e-4 + 1e-5 * abs(ref)`. Boyut farkı ve sonlu olmayan sayılar reddedilir. Hata raporunda katman, aşama, token ve eleman konumu sıfırdan başlar.

JSONL satırları rank sayısını, girdi uzunluğunu, All-Reduce sayısını ve aşama başına en büyük mutlak farkları verir. Ara çıktılar yalnız doğrulama için geçici dosyalara yazılır. Test ayrıca eksik bütçeyi, değiştirilmiş manifest özetini ve kesilmiş ağırlık parçasını reddeder.

Her süreç için 10 MiB hesaplama bütçesi kullanılır. Ağırlıklar, F32 KV alanı, aktivasyonlar, GGML havuzu, geçici yükleme alanı ve QUIC veri rezervasyonu önceden hesaplanır. Süreç RSS'i, TLS ve işletim sistemi giderleri bu hesabın dışındadır.

Kapsam tek Linux makinesinde ayrı CPU süreçleridir. Test doğrudan kütüphaneleri çağırır. C2 sunucusu ve worker-daemon entegrasyonu, fiziksel Android, dağıtık GPU ve C5 token döngüsü açık kalır.
