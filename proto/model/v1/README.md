# infer.model.v1

[Manifest sözleşmesi](model.proto) · [Yerel süreç testi](../../../benchmarks/inference/c3/README.md)

Sürüm 1 yalnız C1 Stories260K F32 profilini kabul eder. Model SHA-256 değeri kaynak GGUF dosyasının tamamını kapsar. Manifest SHA-256 değeri ayrı ve güvenilir bir plandan alınmalıdır. Yerel deneyde üst süreç bu değeri alt süreç argümanı olarak verir. Üretimde C2 sunucusunun doğrulanmış planına bağlanması gerekir.

Manifest en fazla 64 KiB'dir. Alanlar prost ile üretilen sırada kodlanır. Rank sırası ve her rank içinde GGUF tensor sırası sabittir. Tensor adı model yöneticisinin kullandığı biçimde son `.weight` eki çıkarılarak yazılır. Her parça satır ve sütun için başlangıcı dahil, sonu hariç bir dikdörtgendir. GGUF [k,n] matrisi [n,k] satır düzenine karşılık gelir. Parça özeti bu dikdörtgenin satır sıralı, dolgusuz, little-endian F32 baytlarını kapsar.

KV sınırları dört GQA grubunun, FFN sınırları 172 ara birimin dağılımını gösterir. Her rank her iki eksende de en az bir birim alır. Bölünen eksende Q ve attention çıkış hizası 16, K ve V hizası 8, FFN hizası 1 elemandır. Konum, boyut, hizalama, dtype ve rank bilgisi beklenen yerleşimden tekrar türetilerek denetlenir. Sürüm uyuşmazlığı, bilinmeyen alanlar, sıra değişimi, eksik veya fazladan parça ve yanlış özet reddedilir.
