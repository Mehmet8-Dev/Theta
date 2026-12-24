#!/usr/bin/env bash
# Disposable Compose project. Does not touch the development database.
set -euo pipefail
cd "$(dirname "$0")/../.."
features=()
if [[ ${1:-} == --faults ]]; then features=(--features worker-daemon/fault-injection); fi
cargo build --locked -p c2-server -p infer-cli -p worker-daemon "${features[@]}"
binary="${CARGO_TARGET_DIR:-target}/debug/c2-server"
tmp=$(mktemp -d)
project="infer-test-$(openssl rand -hex 6)"
export POSTGRES_PASSWORD=$(openssl rand -hex 24)
read -r first second PG_PORT ETCD_PORT < <(python3 - <<'PY'
import socket
sockets=[socket.socket() for _ in range(4)]
for sock in sockets: sock.bind(("127.0.0.1",0))
print(*(s.getsockname()[1] for s in sockets))
PY
)
export PG_PORT ETCD_PORT
compose() { docker compose -f infrastructure/docker/compose.yaml -p "$project" "$@"; }
cleanup() {
    for pid in "${leader:-}" "${other:-}"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
    done
    compose down --volumes >/dev/null
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'cat "$tmp"/*.log >&2 || true' ERR
compose up -d --wait --wait-timeout 60
export DATABASE_URL="postgres://infer:$POSTGRES_PASSWORD@127.0.0.1:$PG_PORT/infer"
sql() { compose exec -T postgres psql -U infer -d infer -v ON_ERROR_STOP=1 -Atc "$1"; }
probe() { curl -s --noproxy '*' --max-time 1 "http://127.0.0.1:$1/$2" || true; }
await_probe() {
    for _ in {1..100}; do
        if [[ "$(probe "$1" "$2")" == "$3" ]]; then return 0; fi
        sleep .25
    done
    echo "timeout on port $1/$2, expected $3" >&2
    return 1
}
if [[ ${1:-} == --quick ]]; then
    export C2_PORT=$first C2_WEB_PORT=$second C2_DATA_DIR=$tmp
    timeout 100 python3 -B tests/integration/quick.py
    test "$(sql "SELECT count(*) FROM nodes")" = 3
    exit
fi
if [[ ${1:-} == --api || ${1:-} == --api-android ]]; then
    cargo build --locked -p infer-model-manager --example c3 -p infer-inference --example c5
    export C2_PORT=$first C2_API_PORT=$second C2_DATA_DIR=$tmp
    export C2_API_TOKEN=$(openssl rand -hex 32)
    unset C2_WEB_TOKEN C2_GRPC_ADDR
    extra=()
    if [[ $1 == --api-android ]]; then
        # Stage Linux binaries under a disposable target so no physical phone is contacted.
        dest="$tmp/target"
        mkdir -p "$tmp/test1" "$tmp/test2" "$dest/debug/examples" "$dest/aarch64-linux-android/release/examples"
        install -m755 tests/integration/adb_rank.py "$tmp/adb"
        ln -s "$(realpath "$binary")" "$dest/debug/c2-server"
        for example in c3 c5; do
            ln -s "$(realpath "$(dirname "$binary")/examples/$example")" "$dest/debug/examples/$example"
        done
        ln -s "$dest/debug/examples/c5" "$dest/aarch64-linux-android/release/examples/c5"
        export PATH="$tmp:$PATH" CARGO_TARGET_DIR="$dest"
        extra=(--android test1 --android test2 --hub 127.0.0.1)
    fi
    python3 -B benchmarks/inference/c6/launch.py "$2" --ranks 3 "${extra[@]}" >"$tmp/api.log" 2>&1 &
    leader=$!
    await_probe "$first" readyz epoch=1
    python3 -B tests/integration/api.py "$leader"
    ! grep -Eq 'Once upon|little girl' "$tmp/api.log" || exit 1
    if [[ $1 == --api-android ]]; then
        kill "$leader"
        wait "$leader" || true
        leader=
        test -z "$(find "$tmp/test1" "$tmp/test2" -mindepth 1 -print -quit)"
        echo "PASS Android rank simulation, per-device shards and cleanup"
    fi
    exit
fi
if [[ ${1:-} == --faults ]]; then
    export C2_PORT=$first C2_DATA_DIR=$tmp WORKER_LIMIT_MIB=256
    PYTHONPATH=tests/integration timeout 180 python3 -B tests/fault-injection/collectives.py
    test "$(sql "SELECT count(*) FROM runs")" = 5
    test "$(sql "SELECT count(*) FROM runs WHERE status='Failed' AND ended_at IS NOT NULL AND graph_summary->'failure'->>'reason' IS NOT NULL")" = 4
    test "$(sql "SELECT count(*) FROM runs WHERE status='Completed' AND ended_at IS NOT NULL")" = 1
    test "$(sql "SELECT count(*) FROM run_members")" = 15
    test "$(sql "SELECT count(*) FROM benchmark_samples")" = 0
    echo 'B6: four failed runs and one verified recovery persisted'
    exit
fi
if [[ ${1:-} == --sum || ${1:-} == --weighted ]]; then
    export C2_PORT=$first C2_DATA_DIR=$tmp
    timeout 180 python3 -B tests/integration/web.py "$1"
    test "$(sql "SELECT count(*) FROM runs WHERE status='Completed' AND graph_summary->>'kind' IN ('reduce','allreduce') AND graph_summary->>'plan_hash'=encode(plan_hash,'hex')")" = 6
    test "$(sql "SELECT count(*) FROM run_members")" = 20
    test "$(sql "SELECT count(*) FROM benchmark_samples")" = 0
    if [[ $1 == --weighted ]]; then
        test "$(sql "SELECT count(*) FROM runs WHERE graph_summary->'partition'->>'source'='synthetic' AND (graph_summary->'partition'->>'weighted_ns')::bigint < (graph_summary->'partition'->>'equal_ns')::bigint")" = 6
    fi
    echo "$1 passed with six graph summaries and twenty members"
    exit
fi
if [[ ${1:-} == --matmul ]]; then
    export C2_PORT=$first C2_DATA_DIR=$tmp
    timeout 100 python3 -B tests/integration/web.py --matmul
    test "$(sql "SELECT count(*) FROM runs WHERE status='Completed' AND graph_summary->>'kind'='matmul' AND graph_summary->>'plan_hash'=encode(plan_hash,'hex')")" = 1
    test "$(sql "SELECT count(*) FROM run_members")" = 2
    test "$(sql "SELECT count(*) FROM benchmark_samples")" = 0
    echo 'B2/B3: graph summary and two members persisted without U8 benchmark samples'
    exit
fi
if [[ ${1:-} == --n0 ]]; then
    export C2_PORT=$first C2_DATA_DIR=$tmp
    export WORKER_BENCH_DIR=$tmp
    timeout 600 python3 -B tests/integration/web.py --n0
    exit
fi
if [[ ${1:-} == --web ]]; then
    export C2_WEB_TOKEN=$(openssl rand -hex 32)
    export C2_PORT=$first C2_WEB_PORT=$second C2_DATA_DIR=$tmp
    timeout 180 python3 -B tests/integration/web.py
    test "$(sql "SELECT count(*) FROM runs WHERE status='Interrupted'")" = 1
    test "$(sql "SELECT count(*) FROM run_members JOIN runs USING(run_id) WHERE status='Interrupted'")" = 4
    echo "K08: interrupted plan and four participants persisted"
    exit
fi
C2_PORT=$first "$binary" >"$tmp/leader.log" 2>&1 & leader=$!
await_probe "$first" readyz epoch=1
C2_PORT=$second "$binary" >"$tmp/other.log" 2>&1 & other=$!
await_probe "$second" livez alive
sleep 3
await_probe "$second" readyz 'not ready'
await_probe "$first" readyz epoch=1
sql "INSERT INTO nodes(node_id) VALUES(gen_random_uuid());
     INSERT INTO runs(run_id, request_id, plan_hash, epoch, status)
     SELECT gen_random_uuid(),gen_random_uuid(),decode(repeat('01',32),'hex'),1,status
     FROM unnest(ARRAY['Running','Completed']) AS status"
kill "$leader"; wait "$leader" || true; leader=''
await_probe "$second" readyz epoch=2
test "$(sql 'SELECT count(*) FROM nodes')" = 1
test "$(sql 'SELECT status FROM runs ORDER BY status')" = $'Completed\nInterrupted'
compose stop -t 2 etcd
await_probe "$second" readyz 'not ready'
await_probe "$second" livez alive
compose start etcd
await_probe "$second" readyz epoch=3
compose stop -t 5 postgres
await_probe "$second" readyz 'not ready'
await_probe "$second" livez alive
compose start postgres
await_probe "$second" readyz epoch=4
test "$(sql 'SELECT count(*) FROM nodes')" = 1
test "$(sql 'SELECT count(*) FROM audit_events')" = 4
kill "$other"; wait "$other" || true; other=''
timeout 180 python3 -B tests/integration/pairing.py
test "$(sql "SELECT count(*) FROM runs WHERE status='Completed' AND epoch>4")" = 3
test "$(sql "SELECT count(*) FROM runs WHERE status='Cancelled'")" = 1
test "$(sql 'SELECT count(*) FROM benchmark_samples WHERE verified')" = 7
test "$(sql "SELECT count(*) FROM runs WHERE status='Failed'")" = 1
echo 'K05 / K06: verified samples, duplicate control messages and active revocation passed'
echo 'K02 / K08: persisted membership, exclusive leadership, interrupted run and lease recovery passed'
