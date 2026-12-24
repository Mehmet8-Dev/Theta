# P0-C6 · C2 yerel metin API’si

C2 iki ayrı istemciye hizmet verir. Operatör paneli worker yönetimi için 18081 portunu kullanır. CLI araçları doğrudan C2’nin 127.0.0.1:18082 adresine bağlanır. Panel kapalıyken de üretim çalışır. Kayıt, kaynak, pil ve koşu raporları worker’dan C2’ye mTLS gRPC üzerinden ulaşır. Matrisler ve ara sonuçlar worker’lar arasında QUIC üzerinden taşınır. Web paneli yalnızca yönetim verilerini görür.

## Çalıştırma

[PostgreSQL ve etcd kurulumu](../../../README.md) ile [sabit GGUF modelini](../c1/README.md) hazırla. Depo kökünde Linux, Python 3 ve OpenSSL kullan. Başlatıcı tek C2 sürecini çalıştırır. Aynı portlarda ikinci bir C2 başlatma. C2_WEB_TOKEN isteğe bağlıdır. C2_API_TOKEN farklı, en az 32 karakterlik bir anahtar olmalıdır.

```sh
cargo build --locked -p c2-server
cargo build --locked -p infer-model-manager --example c3 -p infer-inference --example c5
export C2_API_TOKEN="$(openssl rand -hex 32)"
export THETA_URL=http://127.0.0.1:18082
python3 -B benchmarks/inference/c6/launch.py "$work/model.gguf" --ranks 3 &
server=$!
```

C2 liderliği aldıktan ve model denemesi bittikten sonra aynı kabukta çalıştır. Anahtarı web paneline girme. Örnekler curl 8.3 veya üstüyle ortam değişkenini okur.

```sh
curl --variable %C2_API_TOKEN --expand-header 'Authorization: Bearer {{C2_API_TOKEN}}' "$THETA_URL/v1/models"
curl -N --variable %C2_API_TOKEN --expand-header 'Authorization: Bearer {{C2_API_TOKEN}}' \
  "$THETA_URL/v1/chat/completions" \
  --json '{"model":"stories260k","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":24,"temperature":0,"stream":true}'
kill "$server"
wait "$server"
```

| Yol | Kapsam |
| --- | --- |
| GET /v1/models | Başlangıçta yüklenip bir adım çalıştırılan stories260k |
| POST /v1/chat/completions | OpenAI biçiminde metin, JSON veya SSE. Başarılı akışın sonu [DONE] |
| POST /v1/messages | Anthropic biçiminde metin veya text blokları, isteğe bağlı system, JSON veya SSE. Başarılı akışın sonu message_stop |
| POST /v1/messages/count_tokens | Aynı biçimlendirme ve tokenizer ile BOS dahil girdi uzunluğu |

Bearer ve x-api-key kabul edilir. Origin içeren istekler ve tek başına tarayıcı oturumu reddedilir. C2_API_PORT portu değiştirir. Anahtar tanımlanmazsa API açılmaz. Oturum verileri, prompt ve üretim içeriği varsayılan günlüklere yazılmaz.

Tek kullanıcı mesajı ham devam metni olarak işlenir. Birden fazla mesaj rol adları ve satır sonlarıyla birleştirilir. Toplam bağlam 128 token. max_tokens varsayılan 32, geçerli aralık 1–128. Kalan bağlam daha kısaysa üretim orada biter. Sıcaklık varsayılan 0, üst sınır Chat için 2 ve Messages için 1. Tek etkin istek sınırı aşılırsa 429 döner. Geçersiz gövde veya desteklenmeyen alan 400, kimlik hatası 401, bilinmeyen model 404, liderlik kaybı 503 verir. Başlamış akışta hata olursa istemci daha önce aldığı parçaları eksik saymalıdır.

## Deney sınırı ve kabul

Bu model kısa İngilizce hikâye tamamlama içindir. Araç çağrıları, kod modeli ve uzun bağlam yoktur. [Claude Code ağ geçidi](https://code.claude.com/docs/en/llm-gateway-protocol) için Messages metin alt kümesi hazırlandı. Claude Code ve agy ile uçtan uca uyumluluk henüz doğrulanmadı.

Başlatıcı C3 ile ağırlıkları hazırlar ve bir günlük geçici test sertifikaları üretir. Her istek 2–4 C5 süreci açar. CPU, CUDA ve Vulkan için tek seçim veya rank sırasına göre bir liste kullanılabilir. C2, çıktıyı doğrudan merkez süreçten alır. Kayıtlı worker-daemon ve Android worker’larına GGUF işi atama henüz açık. C2’nin üyelik kanalı bu deneydeki süreçlerden bağımsızdır.

```sh
tests/integration/c2-restart.sh --api "$work/model.gguf"
```

Test ayrı PostgreSQL ve etcd örnekleri açar. Web paneli kapalıyken üç süreçte iki yanıt biçimini, anahtar ayrımını, hata kodlarını, bağlantı kesilince kaynakların bırakılmasını, süreç kaybını ve yeniden denemeyi denetler.

## GPU ve geçici Android grubu

```sh
python3 -B benchmarks/inference/c6/launch.py "$work/model.gguf" --ranks 3 --backend cuda:0,vulkan:0,cpu
THETA_BACKEND=cuda:0,vulkan:0,cpu tests/integration/c2-restart.sh --api-android "$work/model.gguf"
```

İlk komut gerçek sürücüler gerektirir. İkinci komut iki ADB hedefini Linux üzerinde taklit eder, aynı model parçalarıyla gerçek hesaplama ve QUIC trafiği üretir. Telefon bağlamaz. AMP veya quantization kullanılmaz. Model F32 Stories260K ile sınırlıdır.

[Android GPU deneyi](../../../docs/quick-start.md#gpu) için `--android SERI` ve `--hub PC_IP` kullan. Bu seçimde 0 numaralı süreç bilgisayardadır. Kalan her süreç için bir Android ARM64 hedefi gerekir. CLI her cihazın geçici dosyalarını ayrı tutar. USB bağlantısı koparsa cihaz tarafındaki süreç kendi süre sınırına kadar çalışabilir. Yerel model API’si yalnız loopback üzerinde kalır.

GPU sürücüsü her çağrıdan sonra sonuçları ana belleğe döndürür. Kuyruk, sürücü ve bağlamın ek bellek maliyeti tensor havuzu sayacına dahil değildir. Otomatik seçim hız garantisi vermez. PTX dosyasını yeniden üretmek için libnvrtc.so.12 (12.4.127) ile `python3 backends/cuda/compile.py` çalıştır.
