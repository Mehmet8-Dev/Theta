#!/usr/bin/env python3
"""Rebuild summaries from C2-verified CSV files. No network access needed."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows, peers, size):
    if not rows:
        return "— | — | — | — | — | — | —"
    elapsed = sorted(int(r["elapsed_us"]) for r in rows)
    pct = [elapsed[math.ceil(len(rows)*q)-1] for q in (.50, .95, .99, 1)]
    rate = 2*size*1e6/mean(elapsed)/1048576
    verify = mean(int(r["verify_us"]) for r in rows)
    return " | ".join(map(str, [*pct, round(verify, 2), round(rate, 2), round(rate*peers, 2)]))


def report(root):
    output = ["# QUIC deney özeti", "",
              "Süreler µs, yararlı çift yönlü hızlar MiB/s. Isınma ve kurulum RTT dışında. "
              "Başarısız planda kısmi turlar doğrulanamadığından dağılıma girmez. "
              "100 örnek altındaki p99 yalnızca gözlemdir.", "",
              "| Seri | Grup | Byte/eş | Doğrulanan / planlanan (ısınma hariç) | p50 | p95 | p99 | Maks | Ort. kontrol | Eş başı | Toplam |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for path in sorted(root.glob("*/environment.json")):
        meta = json.loads(path.read_text())
        rows = []
        if meta["status"] == "Completed":
            with path.with_name("samples.csv").open() as f:
                raw = list(csv.DictReader(f))
            if len(raw) != meta["planned"] or any(
                r["run_id"] != meta["run_id"] or int(r["iteration"]) != i+1 or
                int(r["warmup"]) != int(i < meta["warmup"]) for i, r in enumerate(raw)
            ):
                raise ValueError(f"invalid samples: {path}")
            rows = raw[meta["warmup"]:]
            meta["setup_us"] = int(raw[0]["setup_us"])
        key = (meta["series"], tuple(meta["group"]), meta["payload_bytes"],
               meta["revision"], json.dumps(meta["network"], sort_keys=True))
        groups[key].append((path, meta, rows))
    if not groups:
        raise ValueError("no experiments")
    details = []
    for (series, group, size, rev, network), runs in sorted(groups.items()):
        peers = len(group)-1
        pooled = [r for _, _, rows in runs for r in rows]
        planned = sum(m["planned"]-m["warmup"] for _, m, _ in runs)
        label = " + ".join(n[:6] for n in group)
        output.append(f"| {series} | {label} | {size} | {len(pooled)} / {planned} | "
                      f"{summarize(pooled, peers, size)} |")
        details.extend(["", f"## {series} · {label} · {size} B", "",
                        f"Kaynak `{rev[:12]}` · Ortam `{network}`", ""])
        for path, m, rows in sorted(runs, key=lambda r: r[1]["started"]):
            extra = {k: m[k] for k in ("setup_us", "cancel_ms", "recovery_s", "error") if k in m}
            line = (f"{m['status']} · {m['duration_s']:.2f} s · {len(rows)} ölçüm · "
                    f"{m['warmup']} planlanan ısınma · {extra}")
            details.append(f"- [{path.parent.name}]({path.parent.name}/environment.json) · {line}")
            path.with_name("summary.md").write_text("\n".join(
                [*output[:5], output[5], f"| {series} | {label} | {size} | {len(rows)} / "
                 f"{m['planned']-m['warmup']} | {summarize(rows, peers, size)} |", "", line, ""]))
        if series == "N4":
            times = [m["started"] for _, m, _ in runs]
            for label, edge in [("İlk", min(times)), ("Son", max(times))]:
                block = [(m, rs) for _, m, rs in runs if abs(m["started"]-edge) < 120]
                temps = [n["temperature_millicelsius"]/1000 for m, _ in block for n in m["nodes"]
                         if n["id"] in group and n["temperature_millicelsius"] is not None]
                temp = max(temps, default="NA (sensör yok)")
                details.append(f"- {label} iki dakikada başlayan koşular · en yüksek sıcaklık {temp} °C · "
                               + summarize([r for _, rs in block for r in rs], peers, size))
    (root / "summary.md").write_text("\n".join([*output, *details, ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("benchmarks/results"))
    report(parser.parse_args().root)
