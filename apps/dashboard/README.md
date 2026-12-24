# C2 paneli

Node 22 ile bu dizinde `npm ci && npm run build` çalıştır. Kök dizinden [C2'yi başlat](../../README.md). Panel ve worker yönetim uçları aynı portu kullanır. [CLI üretim API’si](../../benchmarks/inference/c6/README.md) ayrı port ve anahtarla çalışır. Vite geliştirme sunucusu tek başına API sağlamaz.

`npx playwright install chromium` sonrasında kökten `tests/integration/c2-restart.sh --web` çalıştır. Senaryo geçici Docker volume'ları, yeni bir CA ve beş bağımsız Linux worker kullanır. Gerçek cihazlara bağlanmaz.
