import { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  ChevronDown,
  LogOut,
  Plus,
  Activity,
  History,
  Monitor,
} from "lucide-react";
import "./style.css";

type Worker = {
  id: string;
  state: string;
  threads: number;
  backends: string[];
  available_bytes: number;
  limit_bytes: number;
  usable_bytes: number;
  battery_percent?: number;
  charging?: boolean;
  temperature_millicelsius?: number;
  excluded?: string;
};
type Snapshot = {
  online: boolean;
  epoch: number;
  nodes: Worker[];
  plan?: {
    state: string;
    id: string;
    participants: string[];
    failure?: { rank: number | null; reason: string; state: string } | null;
    bytes: number;
    rounds: number;
    elapsed_us: number[];
    graph?: {
      kind: "matmul" | "reduce" | "allreduce";
      wire_bytes: number;
      inner_offsets: number[];
      partition?: {
        source: "synthetic" | "measured";
        weighted_ns: number;
        equal_ns: number | null;
        block: number;
      } | null;
      ranks: ({
        max_abs_error: number | null;
        peak_bytes: number;
        remaining_bytes: number;
        columns: [number, number];
        inner: [number, number];
      } | null)[];
    } | null;
  };
  history?: [string, string, string, number, number, number, string | null][];
  pairing?: {
    qr?: string;
    invitation?: object;
    fingerprint?: string;
    result?: boolean;
    pending?: boolean;
  };
};
const failureReasons: Record<string, string> = {
  deadline: "Koşu süresi doldu",
  missing: "Worker kaydı bulunamadı",
  session_changed: "Worker oturumu değişti",
  offline: "Worker çevrimdışı",
  revoked: "Worker erişimi kaldırıldı",
  suspect: "Worker zamanında yanıt vermedi",
  ineligible: "Worker kaynakları yetersiz",
  invalid_completion: "Sonuç doğrulanamadı",
  worker_cancelled: "Worker işlemi iptal etti",
  reservation_rejected: "Worker rezervasyonu reddetti",
  worker_failed: "Worker işlemi tamamlayamadı",
};
const graphName = (kind: string) =>
  kind === "matmul"
    ? "F32 MatMul"
    : kind === "reduce"
      ? "F32 Reduce"
      : "F32 All-Reduce";
const mib = (n: number) =>
  Number.isFinite(n) ? Math.floor(n / 1048576) + " MiB" : "—";
const size = (n: number) =>
  n >= 1048576 ? mib(n) : n ? n / 1024 + " KiB" : "—";
async function request(path: string, body?: object, csrf = "") {
  const response = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "x-csrf-token": csrf },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}
function App() {
  const [auth, setAuth] = useState(""),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [snapshot, update] = useState<Snapshot>(),
    [last, setLast] = useState(0),
    [now, tick] = useState(Date.now());
  const [show, setShow] = useState(false),
    [selected, select] = useState(""),
    [hub, setHub] = useState("");
  const [mode, setMode] = useState("network");
  const [peers, setPeers] = useState<string[]>([]);
  const sum = mode === "reduce" || mode === "allreduce";
  const [address, setAddress] = useState("127.0.0.1:19444"),
    [pairAddr, setPairAddr] = useState("127.0.0.1:18443");
  useEffect(() => {
    request("session")
      .then((v) => setAuth(v.csrf))
      .catch(() => {});
  }, []);
  useEffect(() => {
    if (!auth) {
      update(undefined);
      setShow(false);
      return;
    }
    const stream = new EventSource("/api/events");
    stream.onmessage = (e) => {
      update(JSON.parse(e.data));
      setLast(Date.now());
    };
    stream.onerror = () => {
      request("session").catch((e) => {
        if (e.message === "401") setAuth("");
      });
    };
    const timer = setInterval(() => tick(Date.now()), 1000);
    return () => {
      stream.close();
      clearInterval(timer);
    };
  }, [auth]);
  async function send(action: string, params: object = {}) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const reply = await request(
        action === "login" ? "login" : "action",
        { ...params, action },
        auth,
      );
      if (action === "login") setAuth(reply.csrf);
      if (action === "logout") setAuth("");
    } catch (e) {
      if (e instanceof Error && e.message === "401") {
        setAuth("");
        setError("Oturum açmak için anahtarı kontrol edin.");
      } else if ("weighted" in params && params.weighted) {
        setError(
          "Ağırlıklı plan oluşturulamadı. C2 partition.json dosyasını, cihaz kimliklerini, blok hizasını ve bellek sınırlarını kontrol edin.",
        );
      } else
        setError(
          "İşlem gerçekleşmedi. Adresi, kaynak sınırlarını ve küme durumunu kontrol edin.",
        );
    } finally {
      setBusy(false);
    }
  }
  const warning = error && <p role="alert">{error}</p>;
  if (!auth)
    return (
      <main className="login">
        <div className="mast"><strong>Theta</strong><div className="bar"><h1>Worker yönetimi</h1></div></div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            send("login", {
              token: new FormData(e.currentTarget).get("token"),
            });
          }}
        >
          <label>
            Operatör anahtarı
            <input name="token" type="password" required />
          </label>
          <button disabled={busy}>Giriş yap</button>
        </form>
        {warning}
      </main>
    );
  const nodes = snapshot?.nodes ?? [],
    ready = nodes.filter((n) => n.state === "Ready"),
    eligible = ready.filter(
      (n) =>
        mode === "network" ||
        n.backends.includes(sum ? "theta.sum.v1" : "theta.matmul.v1"),
    ),
    chosen = eligible.filter((n) => peers.includes(n.id) && n.id !== hub),
    p = snapshot?.plan,
    q = snapshot?.pairing;
  const age = Math.max(0, Math.floor((now - last) / 1000)),
    live = snapshot?.online && age < 4,
    locked = busy || !live;
  const active =
    p && ["Preparing", "Prepared", "Running", "Cancelling"].includes(p.state);
  const detail = nodes.find((n) => n.id === selected);
  return (
    <main>
      <div className="mast">
        <header>
          <strong>Theta</strong>
          <button className="light" onClick={() => send("logout")}>
            <LogOut size={16} />
            Çıkış
          </button>
        </header>
        <div className="bar">
          <div>
            <h1>Worker yönetimi</h1>
            <p className={live ? "ok" : "warning"}>
              {live ? "● Canlı · Lider " + snapshot.epoch : "Bağlantı bekleniyor"} ·{" "}
              {last ? age + " sn önce güncellendi" : "Veri bekleniyor"}
            </p>
          </div>
          <button aria-expanded={show} onClick={() => setShow(!show)}>
            <Plus size={20} strokeWidth={3} />
            {show ? "Kapat" : "Cihaz eşleştir"}
          </button>
        </div>
      </div>
      {warning}
      {show && (
        <section>
          <h2>Eşleştirme</h2>
          {q?.qr ? (
            <>
              <p>Telefonda QR kodunu okutun veya PC için daveti indirin. Davet 120 saniye geçerli.</p>
              <img
                width="290"
                src={"data:image/svg+xml;base64," + q.qr}
                alt="Eşleştirme QR"
              />
              {q.invitation && (
                <div>
                  <button onClick={() => {
                    const file = new Blob([JSON.stringify(q.invitation)], { type: "application/json" });
                    const link = document.createElement("a");
                    link.href = URL.createObjectURL(file);
                    link.download = "theta.invite.json";
                    link.click();
                    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
                  }}>PC davetini indir</button>
                  <p>Dosyayı yalnızca katılacak PC’ye güvenli bir kanalla aktarın.</p>
                </div>
              )}
            </>
          ) : q?.fingerprint ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                send("approve", {
                  code: new FormData(e.currentTarget).get("code"),
                });
              }}
            >
              <code>{q.fingerprint}</code>
              <label>
                Cihazdaki ilk 12 hane
                <input name="code" pattern="[a-f0-9]{12}" required />
              </label>
              <button disabled={locked}>Onayla</button>
              <button
                type="button"
                className="light"
                onClick={() => send("reject")}
              >
                Reddet
              </button>
            </form>
          ) : (
            <>
              <p>
                {q?.result === undefined
                  ? "Sunucunun yerel ağ adresini girin. Başka bir cihaz için 127.0.0.1 yerine sunucunun IP adresini kullanın."
                  : q.result
                    ? "Eşleştirildi"
                    : "Davet sona erdi veya reddedildi."}
              </p>
              <label>
                Davet adresi
                <input
                  value={pairAddr}
                  onChange={(e) => setPairAddr(e.target.value)}
                />
              </label>
              <button
                disabled={locked || q?.pending}
                onClick={() => send("pair", { address: pairAddr })}
              >
                Davet oluştur
              </button>
            </>
          )}
        </section>
      )}
      <div className="grid">
        <section>
          <h2>
            <Monitor /> Cihazlar <small>{ready.length} hazır</small>
          </h2>
          {!nodes.length && <p>Bağlı worker yok.</p>}
          {ready.length > 0 && (
            <p className="summary">
              {mib(ready.reduce((total, n) => total + n.usable_bytes, 0))} kullanılabilir · {ready.reduce((total, n) => total + n.threads, 0)} iş parçacığı
            </p>
          )}
          {nodes.map((n) => (
            <button
              className="row" aria-expanded={selected === n.id}
              key={n.id}
              onClick={() => select(n.id === selected ? "" : n.id)}
            >
              <code>{n.id.slice(0, 10)}</code>
              <span>{mib(n.usable_bytes)}</span>
              <b className={n.state === "Ready" ? "ok" : ""}>{n.state === "Ready" ? "Hazır" : n.state}</b><ChevronDown size={16} />
            </button>
          ))}
          {detail && (
            <aside>
              <code>{detail.id}</code>
              <p>
                {detail.threads} iş parçacığı · {detail.backends?.join(", ")}
              </p>
              <p>
                Boş {mib(detail.available_bytes)} · Limit{" "}
                {mib(detail.limit_bytes)}
              </p>
              <p>
                Pil {detail.battery_percent ?? "—"}{" "}
                {detail.charging ? "⚡" : ""} ·{" "}
                {detail.temperature_millicelsius != null
                  ? detail.temperature_millicelsius / 1000 + " °C"
                  : "Sıcaklık yok"}
              </p>
              {detail.excluded && <p>{String(detail.excluded)}</p>}
              <button
                disabled={locked}
                className="danger"
                onClick={() =>
                  confirm("Sertifika iptal edilsin mi?") &&
                  send("revoke", { id: detail.id })
                }
              >
                Sertifikayı iptal et
              </button>
            </aside>
          )}
        </section>
        <section>
          <h2>
            <Activity /> Worker testi
          </h2>
          {p && (
            <aside>
              <b>{p.state}</b> ·{" "}
              {p.graph
                ? graphName(p.graph.kind)
                : size(p.bytes) + " · " + p.rounds + " tur"}{" "}
              · {p.participants.length} cihaz
              <p>
                <code>{p.id}</code>
              </p>
              {p.failure && (
                <p role="alert">
                  {failureReasons[p.failure.reason] ?? p.failure.reason}
                  {p.failure.rank !== null && <> · Rank {p.failure.rank}</>}
                  {" · "}
                  {p.failure.state}
                </p>
              )}
              {p.graph?.partition && (
                <div>
                  <b>
                    {p.graph.partition.source === "synthetic"
                      ? "Sentetik profil"
                      : "Ölçüm profili"}
                  </b>
                  <p>
                    K sınırları · {p.graph.inner_offsets.join(" / ")} · Blok{" "}
                    {p.graph.partition.block}
                  </p>
                  <p>
                    Tahmini en uzun süre · Ağırlıklı{" "}
                    {p.graph.partition.weighted_ns} ns · Eşit{" "}
                    {p.graph.partition.equal_ns === null
                      ? "belleğe sığmıyor"
                      : p.graph.partition.equal_ns + " ns"}
                  </p>
                </div>
              )}
              {p.state === "Completed" &&
                (p.graph ? (
                  <>
                    <p>Doğrulanan çıktı · 4 × 7 · {p.graph.wire_bytes} B</p>
                    <p>
                      En büyük mutlak hata ·{" "}
                      {p.graph.ranks[0]?.max_abs_error?.toExponential(3)}
                    </p>
                    {p.graph.ranks.map(
                      (rank, i) =>
                        rank && (
                          <div key={i}>
                            Rank {i} ·{" "}
                            {p.graph?.kind === "matmul" ? "Sütun" : "K"} [
                            {(p.graph?.kind === "matmul"
                              ? rank.columns
                              : rank.inner
                            ).join(", ")}
                            ) · Tepe {rank.peak_bytes} B · Kalan{" "}
                            {rank.remaining_bytes} B
                          </div>
                        ),
                    )}
                  </>
                ) : (
                  <p>Son tur {p.elapsed_us.at(-1)} µs</p>
                ))}
              {p.state === "Prepared" && (
                <button
                  disabled={locked}
                  onClick={() => send("start", { id: p.id })}
                >
                  Başlat
                </button>
              )}
              {active && (
                <button
                  disabled={locked}
                  className="light"
                  onClick={() => send("cancel", { id: p.id })}
                >
                  İptal et
                </button>
              )}
            </aside>
          )}
          {!active && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const data = new FormData(e.currentTarget);
                if (sum) {
                  send(mode, {
                    id: hub,
                    address,
                    peers: chosen.map((n) => n.id),
                    weighted: data.get("partition") === "weighted",
                  });
                  return;
                }
                if (mode === "matmul") {
                  send("matmul", { id: hub, address, peer: data.get("peer") });
                  return;
                }
                send("plan", {
                  id: hub,
                  address,
                  rounds: Number(data.get("rounds")),
                  bytes: Number(data.get("bytes")),
                });
              }}
            >
              <label>
                İşlem
                <select
                  value={mode}
                  onChange={(e) => {
                    setMode(e.target.value);
                    setPeers([]);
                    setHub("");
                  }}
                >
                  <option value="network">Ağ testi</option>
                  <option value="matmul">Dağıtık matris çarpımı</option>
                  <option value="reduce">Reduce · Merkezde topla</option>
                  <option value="allreduce">All-Reduce · Topla ve dağıt</option>
                </select>
              </label>
              <label>
                PC worker
                <select
                  value={hub}
                  required
                  onChange={(e) => {
                    setHub(e.target.value);
                    setPeers([]);
                  }}
                >
                  <option value="">Merkez seçin</option>
                  {eligible.map((n) => (
                    <option key={n.id} value={n.id}>
                      {n.id}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                QUIC adresi
                <input
                  required
                  value={address}
                  onChange={(e) => setAddress(e.target.value)}
                />
              </label>
              {sum ? (
                <>
                  <p>F32 · X[4,8] × W[8,7] · K ekseninde SUM · Tohum 42</p>
                  <label>
                    K dağılımı
                    <select name="partition">
                      <option value="equal">Eşit</option>
                      <option value="weighted">
                        Ağırlıklı · C2 partition.json
                      </option>
                    </select>
                  </label>
                  {hub && (
                    <fieldset>
                      <legend>Diğer worker’lar ({chosen.length}/4)</legend>
                      {eligible
                        .filter((n) => n.id !== hub)
                        .map((n) => (
                          <label key={n.id}>
                            <input
                              type="checkbox"
                              checked={peers.includes(n.id)}
                              disabled={
                                chosen.length >= 4 && !peers.includes(n.id)
                              }
                              onChange={(e) =>
                                setPeers(
                                  e.target.checked
                                    ? [...peers, n.id]
                                    : peers.filter((id) => id !== n.id),
                                )
                              }
                            />
                            <code>{n.id}</code>
                          </label>
                        ))}
                    </fieldset>
                  )}
                </>
              ) : mode === "matmul" ? (
                <>
                  <label>
                    İkinci worker
                    <select key={hub} name="peer" required defaultValue="">
                      <option value="">Eş seçin</option>
                      {ready
                        .filter(
                          (n) =>
                            n.id !== hub &&
                            n.backends.includes("theta.matmul.v1"),
                        )
                        .map((n) => (
                          <option key={n.id} value={n.id}>
                            {n.id}
                          </option>
                        ))}
                    </select>
                  </label>
                  <p>F32 · X[4,8] × W[8,7] · 3 + 4 sütun · Tohum 42</p>
                </>
              ) : (
                <div className="grid">
                  <label>
                    Yük
                    <select name="bytes">
                      <option value="8192">8 KiB</option>
                      <option value="16777216">16 MiB</option>
                    </select>
                  </label>
                  <label>
                    Tur
                    <input
                      type="number"
                      min="1"
                      max="1000"
                      name="rounds"
                      defaultValue="5"
                      required
                    />
                  </label>
                </div>
              )}
              <button
                disabled={
                  locked || eligible.length < 2 || (sum && !chosen.length)
                }
              >
                Plan hazırla
              </button>
            </form>
          )}
        </section>
      </div>
      <section>
        <h2>
          <History /> Koşu geçmişi
        </h2>
        {snapshot?.history?.length ? (
          <table>
            <thead>
              <tr>
                {["Koşu", "Durum", "Bitiş (UTC)", "Yük", "Tur", "Ort. RTT"].map(
                  (v) => (
                    <th key={v}>{v}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {snapshot.history.map(
                ([id, status, time, bytes, count, avg, kind]) => (
                  <tr key={id}>
                    <td>
                      <code title={id}>{id.slice(0, 12)}</code>
                    </td>
                    <td>{status}</td>
                    <td>{time}</td>
                    <td>{kind ? graphName(kind) : size(bytes)}</td>
                    <td>{kind ? "—" : count}</td>
                    <td>{count ? avg + " µs" : "—"}</td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        ) : (
          <p>Henüz kayıt yok.</p>
        )}
      </section>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
