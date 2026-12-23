# Wi-Fi 6 deney planı

**Karar sorusu** — Aynı PC worker ile hangi Android cihaz grubu, tek yanıt üretiminde iletişime ayırabildiğimiz zamana sığar?

Modem Wi-Fi 6 destekliyor. Telefon ve tabletlerin gerçekten kullandığı standart, kanal, PC bağlantısı ve gecikmeler henüz ölçülmedi. Bu belge sonuç içermez.

## Deney kaydı

- PC için Ethernet varsa ilk seri kablolu, ikinci seri mevcut Wi-Fi bağlantısıyla yapılır. Ethernet yoksa yalnızca mevcut bağlantı ile çalışılır ve bu fark kaydedilir.
- P1, P2, P3 ve T1 için model, OS, bağlantı standardı, bant, kanal genişliği, sinyal, pil, şarj ve termal durum kaydedilir. Desteklenmeyen sensörler NA olur. SSID ve cihaz seri numarası dışa aktarılmaz.
- Aynı cihaz konumu ve aynı PC güç profili kullanılır. Ortam trafiği, sürüm, commit veya kaynak özeti, seed, bağlantı sayısı ve tampon limitleri her koşuya yazılır.
- Ağ ölçümleri PC'nin monoton saatinden alınır. Ayrı cihaz saatlerini çıkararak tek yönlü gecikme hesaplanmaz.

## A9 matrisi

| Seri | Katılımcılar | Yük ve amaç |
|---|---|---|
| N0 | PC loopback | 8 KiB, 16 MiB. Yerel protokol ve kopyalama maliyeti |
| N1 | PC ve sırayla her Android | 8 KiB. Soğuk bağlantı ve kalıcı akış gecikmesi ayrı |
| N2 | PC ve en hızlı iki Android, sonra dört Android | 8 KiB eşzamanlı dağıtım ve yanıt. En son gerekli yanıtın dönüş süresi |
| N3 | N1 ve N2 grupları | 16 MiB. Akış başına ve toplam yararlı byte/s, bellek, iptal süresi |
| N4 | PC ve dört Android | 15 dakika 8 KiB seri tur. İlk ve son iki dakikada gecikme ve termal değişim |
| N5 | N2 grubu | Bir cihazın Wi-Fi bağlantısını kes, sonra geri getir. Kayıp ve toparlanma kaydı |

1. Sabit seed ile yük üret. Bağlantı kuruluşunu ayrı kaydet. İlk 20 küçük ve 3 büyük turu ısınma olarak etiketle.
2. Grup başına üç seri çalıştır. Her seride 8 KiB için 1000, 16 MiB için 30 ölçülen tur önerilir. Büyük yükte yetersiz bütçe varsa koşuyu atlama gerekçesini kaydet. Küçük örneklemde p99'u güvenilir kuyruk tahmini olarak yorumlama.
3. PC ilk gönderimi başlatınca süreyi başlat. Son beklenen tam yanıt geldiğinde durdur. Deterministik içerik doğrulamasını ayrıca zamanla. Her seride biten, bozulan, iptal edilen ve süre aşan tur sayısını toplamla birlikte raporla.
4. Başarılı turların p50/p95/p99 ve maksimumunu, uçtan uca geçen süreyi ve hataları birlikte ver. N5 hata enjeksiyonunu normal gecikme havuzuna katma.

```text
benchmarks/results/<run_id>/
  environment.json
  samples.csv
  summary.md
```

CSV başlığı önerisi

```csv
run_id,series,group,iteration,warmup,payload_bytes,elapsed_us,verify_us,status,last_rank,peak_buffer_bytes
```

## Ağ gözleminden hız kararına

8 KiB, tek konumda 4096 elemanlı FP16 aktivasyonun örnek büyüklüğüdür. 2048 konum için aynı varsayım 16 MiB verir. P0 yükleri bu uzunluklarda sentetik U8 dizileridir. N2 bir fan-out ve fan-in ölçümüdür. Toplama, GPU senkronizasyonu veya gerçek all-reduce süresini vermez.

R2'de aynı gruplarla önce doğru reduce + broadcast uygula. Her token için sıralı tüm collective sürelerini ve gerçek hesaplamayı birlikte ölç. Ortalama turu kaba eleme için kullan. Ayrı p95 değerlerini toplayıp token p95'i olarak sunma.

**Örnek bütçe** — 32 katman, katman başına iki sıralı collective ve 10 token/s hedefi varsayılsın. Bir token 100 ms sürmelidir. Hesap ve diğer işler 60 ms tutarsa iletişime 40 ms, 64 collective başına ortalama 0,625 ms düşer. Bunlar hedef örneğidir. Gerçek grafik, örtüşme ve cihaz ölçümleri sonucu değiştirir.

R4'te aynı model ve aynı token dizileri ile PC yerel ve dağıtık koşuları sırayla tekrarla. İlk token süresini, decode token/s değerini ve token aralığı p95'ini raporla. Kazanç tekrarlar arasındaki oynaklığı aşmıyorsa hız artışı iddia etme. Daha yavaş bir grup yalnızca modele bellek sağlıyorsa bunu kapasite sonucu olarak ayrı işaretle.
