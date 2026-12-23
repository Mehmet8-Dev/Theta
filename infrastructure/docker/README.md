# Yerel C2 geliştirme ortamı

Depo kökünde Bash, Docker Compose v2, OpenSSL ve Cargo kullanılır. Bu PC'de Cargo sistem PATH'inde yoksa, bu çalışma alanındaki araçları aşağıdaki komutlarla mevcut kabuğa alabilirsin. Başka bir makinede Rust 1.88 ve üzeri yeterlidir.

```bash
if ! command -v cargo >/dev/null && test -x ../../work/cargo/bin/cargo; then
    export CARGO_HOME="$(realpath ../../work/cargo)"
    export RUSTUP_HOME="$(realpath ../../work/rustup)"
    export CARGO_TARGET_DIR="$(realpath ../../work/target)"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
```

## İlk başlatma

```bash
mkdir -p var
(umask 077; test -f var/postgres-password || openssl rand -hex 24 >var/postgres-password)
export POSTGRES_PASSWORD="$(cat var/postgres-password)"
export DATABASE_URL="postgres://infer:${POSTGRES_PASSWORD}@127.0.0.1:15432/infer"
docker compose -f infrastructure/docker/compose.yaml up -d --wait
cargo run --locked -p c2-server
```

Parola kalıcı volume ile aynı kaldığı sürece sonraki açılışlarda da aynı komutlar kullanılır. `var/` Git dışında kalır. Yeni kabukta Compose komutlarından önce `POSTGRES_PASSWORD` değişkenini tekrar yükle. İmajlar ve Cargo bağımlılıkları ilk kurulumda ağ erişimi ister.

## Kontrol ve yeniden başlatma

Başka bir terminalde depo kökünde çalıştır.

```bash
curl -i http://127.0.0.1:18080/livez
curl -i http://127.0.0.1:18080/readyz
export POSTGRES_PASSWORD="$(cat var/postgres-password)"
docker compose -f infrastructure/docker/compose.yaml restart
```

`livez` süreç çalışırken 200, `readyz` doğrulanmış liderlik ve PostgreSQL erişimi varken 200 ile epoch döndürür. Başlangıç, yedek süreç veya kesinti sırasında 503 beklenir. etcd lease süresi 10 saniye. Süreç kaybı sonrasında devralma anlık değildir. C2'yi Ctrl+C ile, servisleri `docker compose -f infrastructure/docker/compose.yaml down` ile durdur. Named volume'lar korunur.

C2, PostgreSQL ve etcd portları sırasıyla `C2_PORT` (18080), `PG_PORT` (15432) ve `ETCD_PORT` (12379) ile değiştirilebilir. PostgreSQL portu değişirse DATABASE_URL de güncellenir. etcd yerel geliştirme ağına özeldir. Yönetim portlarını LAN'a açma.

## İzole test

`tests/integration/c2-restart.sh` Python 3 ve curl ile rastgele bir Compose projesi başlatır. İki C2 çalıştırır, bağımlılıkları kesip geri getirir. Çıkışta sadece oluşturduğu test projesini ve onun volume'larını siler.
