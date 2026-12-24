# İkinci Linux PC’yi Theta ağına ekleme

Yeni bilgisayarda yalnızca infer-cli ve worker-daemon gerekir. PostgreSQL, etcd ve C2 ilk PC’de kalır. Linux x86-64 test paketini açıp theta-worker dizinine gir. Paket OpenSSL 3, glibc ve libstdc++ kullanır. Uyum sorunu varsa aynı sürümün kaynak dizininde aşağıdaki komutlarla yerel derleme yap.

```bash
cargo build --locked -p infer-cli -p worker-daemon
cd "${CARGO_TARGET_DIR:-target}/debug"
```

## Bir defalık eşleştirme

1. İlk PC’nin yerel IP adresini belirle. Örnekte 192.168.1.20 kullanılıyor. C2_GRPC_ADDR bu IP üzerinde 18444 portunu dinlemeli. İlk PC merkez worker ise WORKER_QUIC_ADDR aynı IP üzerinde 19444 portunu kullanmalı. Yerel ağda ikinci PC’den ilkine TCP 18443, TCP 18444 ve UDP 19444 erişimi gerekir.
2. İkinci PC’de aşağıdaki dizini hazırla. Bu dizinde yeni PC’ye ait özel anahtar saklanır.

```bash
umask 077
mkdir -p "$HOME/.local/share/theta"
```

3. İlk PC’de paneli aç. **Cihaz eşleştir** düğmesine basıp davet adresine 192.168.1.20:18443 yaz. **Davet oluştur** ve ardından **PC davetini indir** düğmesine bas. 120 saniye içinde theta.invite.json dosyasını güvenli bir kanalla ikinci PC’deki ikili dosyaların yanına aktar. İlk PC’nin worker.pem, ca.pem veya operatör anahtarını paylaşma.
4. İkinci PC’de çalıştır.

```bash
./infer-cli pair theta.invite.json "$HOME/.local/share/theta/worker.pem"
```

5. Terminal ve paneldeki CSR SHA256 değerlerinin tamamını karşılaştır. Eşleşiyorsa panelde **Onayla** düğmesine bas. Eşleştirmeden sonra davet dosyasının iki kopyasını da sil.

## Worker başlatma

Aşağıdaki IP’yi ilk PC’nin adresiyle değiştir. Sonraki bağlantılarda yalnızca bu komutu çalıştır.

```bash
./worker-daemon 192.168.1.20:18444 "$HOME/.local/share/theta/worker.pem"
```

Terminal açık kaldıkça worker çalışır. Ctrl+C ile durdurabilirsin. Panelde yeni kimliğin Hazır görünmesini bekle. İki PC ile ilk deneme için ağ testi seç, ilk PC’yi merkez yap ve QUIC adresine 192.168.1.20:19444 yaz. 8 KiB ve 5 tur ile planı hazırla ve başlat.

Bu üyelik ağ testi, matris çarpımı, Reduce ve All-Reduce için kullanılabilir. C6 metin API’si henüz kayıtlı PC’lere GGUF işi göndermiyor.

SSH erişimi varsa [CLI ile tek komutta kurulum](../quick-start.md) kullanabilirsin.
