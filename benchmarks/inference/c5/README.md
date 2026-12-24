# P0-C5 · Dağıtık token üretimi

[Model kurulumu](../c1/README.md) · [Yerel üretim](../c2/README.md) · [Ağırlık yerleşimi](../c3/README.md) · [Katman karşılaştırması](../c4/README.md)

Linux üzerinde depo kökünden çalıştır. İlk iki satır, henüz indirilmediyse sabit Stories260K modelini ve llama.cpp referansını hazırlar.

```sh
work=$(mktemp -d)
benchmarks/inference/c1/check.sh "$work"
python3 -B benchmarks/inference/c5/run.py "$work/model.gguf" --ranks 3 --prompt "Once upon a time" --max-new 50
python3 -B benchmarks/inference/c5/run.py "$work/model.gguf" --ranks 2 --prompt Once --max-new 16 --sampling 42:0.8
python3 -B benchmarks/inference/c5/run.py "$work/model.gguf" --check > "$work/c5.jsonl"
```

Varsayılan seçim greedy. İkinci komutta tohum 42, sıcaklık 0,8. Deney girdileri komut satırında görünür. Test modu yalnız sabit örnekler kullanır ve token kimlikleriyle metni JSONL biçiminde yazar.

## Bir istek

- C3 hazırlığı ağırlıkları yerel dizinlere dağıtır. Denetleyici girdi ve çıktı dönüşümü için GGUF dosyasını açar. Rank süreçleri yalnız kendilerine atanmış ağırlıkları yükler. Her istek yeni sertifika ve QUIC bağlantılarıyla başlar.
- İlk geçiş tüm girdiyi, sonraki geçişler birer token işler. Her rank beş katmanın K ve V değerlerini kendi KV başlıkları için saklar. RoPE ve nedensel attention konumu önceki KV uzunluğundan başlar. İstek bütçesi, BOS ve yanıt dahil en fazla 128 konumdur.
- Yalnız merkez son logits değerlerinden bir token seçer. Tüm rank'lar yerel KV konumlarını denetler. Merkez bir sonraki adımı başlatmadan önce her eşten aynı token ve konum için onay alır. EOS onaylanır ve metne eklenmez. Son seçilen token'ın yeniden hesaba girmesi gerekmez.
- Rank sonuçları kapanış onayından sonra yazılır. Denetleyici tüm süreçlerin başarıyla bitmesini ve sonuçların aynı olmasını bekler. Hata durumunda kısmi sonuç kullanılmaz. Süreç zaman aşımı 30 saniyedir. Yeniden deneme yeni bir istekle baştan yapılır. Ağırlıklar tekrar kullanılabilir, KV verisi aktarılamaz.

## Kabul

2, 3 ve 4 rank için greedy, sabit tohum, EOS, bağlam sonu ve sıfır üretim sınırı sınanır. Beş senaryonun her birinde üretilen kimlikler, metin ve durma nedeni tek CPU referansıyla karşılaştırılır. EOS dalını zorlamak için 196 tohumu ve çok yüksek sıcaklık kullanılır.

Üçlü grupta üçüncü seçimden önce merkez ve son eş ayrı koşularda duraklatılır. Denetleyici yalnız kendi başlattığı ilgili sürece SIGKILL gönderir. Sağ kalanların hata ile çıkması, ağ rezervasyonunu iade etmesi ve hiçbir sürecin sonuç yayımlamaması beklenir. Son koşu yeni kimliklerle yeniden üretimi doğrular.

Bu deney tek PC üzerinde GGML CPU ve loopback QUIC kullanır. Ağırlıklar C3 yerel süreç kanalıyla hazırlanır. C2 sunucusu, worker-daemon, fiziksel Android, dağıtık GPU ve C6 yanıt akışı bu deneyin dışındadır.
