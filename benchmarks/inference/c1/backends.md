# C1.1–C1.5 · F32 projeksiyonları

[Model ve doğruluk eşiği](README.md) · [İş sırası](../../../docs/plans/P0-C.md) · [ADR-07](../../../docs/adr/README.md)

## Yürütme

`infer_inference::logits` GGML CPU referansını korur. Yeniden kullanılabilir `Session::new` üzerinden backend seçilir. C1 komutunda `THETA_BACKEND` varsayılan olarak `cpu` değerini alır.

| Seçim | Kapsam |
|---|---|
| cpu | Tek iş parçacıklı GGML. |
| cuda:0 | Linux ve Windows x86-64 üzerinde NVIDIA sürücüsü, cudarc ve gömülü PTX. Derleme için nvcc gerekmez. |
| vulkan:0 | wgpu Vulkan ve WGSL. Ayrık ve entegre GPU’lar sıralanır. Yazılım adaptörleri dışlanır. |
| auto | Önce CUDA 0, sonra Vulkan 0 denenir. İkisi de kullanılamazsa CPU seçilir. |

Dizin sıfırdan başlar. Cihaz numarası verilmezse 0 kullanılır. Otomatik sıra performans tahmini yapmaz. GPU açılışında dikdörtgen bir çarpımın altı çıktısı denetlenir. Açık cihaz seçimi başarısız olursa hata döner. Otomatik modda GPU hesaplama hatası dönerse kısmi sonuç atılır ve tüm girdi CPU üzerinde bir kez yeniden hesaplanır. Uyarılar oturumda saklanır. Süreci sonlandıran sürücü arızaları bu mekanizmanın dışındadır.

`infer-backend` X[m,k] ve W[n,k] için X × Wᵀ hesaplatır. C1 sınırları m ≤ 128, n ve k ≤ 512. Beş katmanın Q/K/V, attention çıkışı ve FFN gate/up/down çarpımları ile son sözlük projeksiyonu toplam 36 çağrıdır. GPU yolları kendi çekirdeklerini kullanır. Her çağrı girdileri cihaza aktarır ve sonucu ana belleğe geri alır. Vulkan oturum tamponlarını tekrar kullanır. RMSNorm, RoPE dönüşümü, nedensel GQA, SwiGLU, residual ve toplama artık GPU üzerinde de çalışır. Konum katsayıları, KV depolama ve token örnekleme ana bellekte kalır. [Worker ve dağıtık model çalıştırma](../../../docs/quick-start.md#gpu) ortak cihaz seçimini kullanır.

## Linux

```sh
work=$(mktemp -d)
benchmarks/inference/c1/check.sh "$work"
benchmarks/inference/c1/compare.sh "$work" cpu cuda vulkan:0
# İkinci Vulkan GPU varsa
benchmarks/inference/c1/compare.sh "$work" vulkan:1
```

Release derlemesinde her cihaz ve girdi için 10 ısınma, ardından 100 tur uygulanır. `THETA_SAMPLES` değişkeniyle sayı değişir. Zaman aralığı token kimliklerinden son konumun 512 logits değerine kadardır. Model ve oturum açılışı, llama.cpp ve doğrulama sürenin dışındadır. Her turda tüm değerler ve ilk beş sıra karşılaştırılır. Sıcak turlarda backend değişirse seri reddedilir. Yüzdelikler yukarı yuvarlanmış sıradan alınır. Küçük modelin kısa girdi sonuçlarını tam metin üretimine genelleme.

## Fiziksel Android

Linux üzerinde NDK, Rust aarch64-linux-android hedefi ve ADB gerekir. Aynı çalışma dizinini kullan. Cihaz seri numarasını `adb devices` çıktısından seç.

```sh
benchmarks/inference/c1/android.sh "$work" "$ANDROID_SERIAL"
```

Betik ARM64 release örneğini derler. Yalnız seçilen cihazın geçici dizinine ikili dosyayı, model ve referans logits dosyalarını gönderir. CPU ile Vulkan’ı ayrı çalıştırır ve çıkışta kendi dizinini temizler. APK kurulmaz. Fiziksel ölçümleri ve cihaz kimliklerini Git dışında tut. Ertelenen fiziksel kabulde üç girdide doğruluk ve gecikme sonuçlarını kaydet.
