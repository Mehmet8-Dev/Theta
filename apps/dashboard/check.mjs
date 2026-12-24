import { chromium, expect } from "@playwright/test";
import { spawn } from "node:child_process";
import { once } from "node:events";
const [node, hub, addr, cli] = process.argv.slice(2);
import http from "node:http";
const upstream = "127.0.0.1:" + process.env.C2_WEB_PORT;
let cut = false;
const streams = new Set();
const proxy = http.createServer((req, res) => {
  const headers = { ...req.headers, host: upstream };
  if (headers.origin) headers.origin = "http://" + upstream;
  const out = http.request(
    "http://" + upstream + req.url,
    { method: req.method, headers },
    (incoming) => {
      res.writeHead(incoming.statusCode, incoming.headers);
      if (req.url === "/api/events") {
        streams.add(res);
        res.on("close", () => streams.delete(res));
        if (cut) {
          res.destroy();
          return;
        }
      }
      incoming.pipe(res);
    },
  );
  res.on("close", () => out.destroy());
  out.on("error", () => res.destroy());
  req.pipe(out);
});
proxy.listen(0, "127.0.0.1");
await once(proxy, "listening");
const base = "http://127.0.0.1:" + proxy.address().port;
const browser = await chromium.launch();
const page = await browser.newPage();
const api = page.request;
const button = (name) => page.getByRole("button", { name, exact: true });
const label = (text) => page.getByLabel(text);
const check = async (text) =>
  expect(page.getByText(text).first()).toBeVisible({ timeout: 15000 });
page.on("pageerror", (e) => console.error(e.message));
try {
  await page.goto(base);
  expect(
    (
      await api.post(base + "/api/action", { data: { action: "logout" } })
    ).status(),
  ).toBe(401);
  await label("Operatör anahtarı").fill(process.env.C2_WEB_TOKEN);
  await button("Giriş yap").click();
  await check("5 hazır");
  if (process.env.THETA_SCREENSHOT) {
    await page.evaluate(() => Promise.all(document.getAnimations().map(a => a.finished)));
    await page.mouse.move(0, 0);
    await page.screenshot({path: process.env.THETA_SCREENSHOT, fullPage: true, animations: "disabled"});
  }
  expect(
    (
      await api.post(base + "/api/action", { data: { action: "logout" } })
    ).status(),
  ).toBe(403);
  await button("Cihaz eşleştir").click();
  await label("Davet adresi").fill(addr);
  await button("Davet oluştur").click();
  await expect(page.getByRole("img")).toBeVisible();
  const dir = process.env.C2_DATA_DIR;
  const download = page.waitForEvent("download");
  await button("PC davetini indir").click();
  const invite = await download;
  const file = "theta.invite.json";
  expect(invite.suggestedFilename()).toBe(file);
  await invite.saveAs(dir + "/" + file);
  const client = spawn(cli, ["pair", dir + "/" + file, dir + "/web.pem"]);
  const exit = once(client, "exit");
  const [buffer] = await once(client.stderr, "data");
  const digest = buffer.toString().trim().split(" ")[2];
  await check(digest.match(/.{4}/g).join(" "));
  await expect(page.locator('input[name="code"]')).toHaveCount(0);
  await button("Onayla").click();
  expect((await exit)[0]).toBe(0);
  await check("Eşleştirildi");
  await label("PC worker").selectOption(node);
  await label("QUIC adresi").fill(hub);
  await button("Plan hazırla").click();
  await check("Prepared");
  const id = await page.locator("aside code").innerText();
  await page.reload();
  await check(id);
  await button("Başlat").dblclick();
  await check("Completed");
  await check("5 hazır");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  expect(await (await api.get(base + "/metrics")).text()).toContain(
    "infer_transfer_bytes_total 327680",
  );
  await label("İşlem").selectOption("matmul");
  await label("PC worker").selectOption(node);
  await label("QUIC adresi").fill(hub);
  await label("İkinci worker").selectOption({ index: 1 });
  await button("Plan hazırla").click();
  await check("Prepared");
  await button("Başlat").click();
  await check("Doğrulanan çıktı");
  await check("En büyük mutlak hata");
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await expect(page.locator("tbody")).toContainText("F32 MatMul");
  console.log("B3: browser matmul verified");
  await label("İşlem").selectOption("allreduce");
  await label("PC worker").selectOption(node);
  await label("K dağılımı").selectOption("weighted");
  const peers = page.getByRole("checkbox");
  await expect(peers).toHaveCount(4);
  for (const peer of await peers.all()) await peer.check();
  await button("Plan hazırla").click();
  await check("Prepared");
  await button("Başlat").click();
  await check("Rank 0 · K [0, 3)");
  await check("Sentetik profil");
  await check("Ağırlıklı 70 ns · Eşit 130 ns");
  await expect(page.locator("tbody")).toContainText("F32 All-Reduce");
  console.log("B5: browser weighted all-reduce verified");
  cut = true;
  for (const stream of streams) stream.destroy();
  await check("Bağlantı bekleniyor");
  cut = false;
  await check("Canlı");
  await button("Çıkış").click();
  await check("Giriş yap");
  expect((await api.get(base + "/api/session")).status()).toBe(401);
  console.log(
    "K09: browser session, CSRF, enrollment, reload, SSE and verified transfer passed",
    id,
  );
} finally {
  await browser.close();
  proxy.close();
  proxy.closeAllConnections();
}
