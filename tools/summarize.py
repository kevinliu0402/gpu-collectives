"""Turn results/*.csv and results/ddp.jsonl into results/SUMMARY.md.

  python tools/summarize.py --results results
"""
import argparse
import csv
import glob
import json
import os
import re


def read_csv(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def human(b):
    b = int(b)
    for unit, s in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if b >= s:
            return f"{b / s:g} {unit}"
    return f"{b} B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = a.results
    md = ["# Multi-GPU all-reduce and DDP results\n"]
    if os.path.exists(f"{R}/env.txt"):
        md.append("```\n" + open(f"{R}/env.txt").read().strip() + "\n```\n")

    # NCCL's chosen transport, from NCCL_DEBUG=INFO
    lines = []
    for p in glob.glob(f"{R}/nccl_debug.*.txt"):
        for ln in open(p, errors="replace"):
            if re.search(r"Channel \d+(/\d+)? : .* via ", ln) or "NCCL version" in ln:
                lines.append(ln.split("NCCL INFO", 1)[-1].strip())
    if lines:
        seen = list(dict.fromkeys(lines))[:8]
        md.append("NCCL transport (from `NCCL_DEBUG=INFO`):\n```\n" + "\n".join(seen) + "\n```\n")

    link = read_csv(f"{R}/link.csv")
    if link:
        md.append("## Link bandwidth (256 MB transfers)\n")
        md.append(table(["test", "src", "dst", "GB/s or flag"], [[r["test"], r["src"], r["dst"], r["gbps"]] for r in link]))

    sz = read_csv(f"{R}/allreduce_sizes.csv")
    if sz:
        md.append("\n## All-reduce bus bandwidth vs message size (GB/s, nccl-tests convention; time in µs)\n")
        algos = ["ring", "naive", "nccl"]
        by = {}
        for r in sz:
            by.setdefault(int(r["bytes"]), {})[r["algo"]] = r
        rows = []
        for b in sorted(by):
            rows.append([human(b)] + [f"{float(by[b][x]['busbw_gbps']):.2f} ({float(by[b][x]['us']):.0f} µs)"
                                      if x in by[b] else "–" for x in algos]
                        + [f"{float(by[b]['ring']['busbw_gbps']) / float(by[b]['nccl']['busbw_gbps']) * 100:.0f}%"
                           if 'ring' in by[b] and 'nccl' in by[b] else "–"])
        md.append(table(["message", "my ring", "naive reduce+broadcast", "NCCL", "ring / NCCL"], rows))

    ch = read_csv(f"{R}/ring_chunks.csv")
    if ch:
        md.append("\n## Ring pipelining: chunk size (bus bandwidth, GB/s)\n")
        md.append(table(["message", "chunk", "µs", "busbw"],
                        [[human(r["bytes"]), human(r["chunk_bytes"]), r["us"], r["busbw_gbps"]] for r in ch]))

    if os.path.exists(f"{R}/ddp.jsonl"):
        rows = [json.loads(x) for x in open(f"{R}/ddp.jsonl") if x.strip()]
        base = {r["accum"]: r["step_ms"] for r in rows if r["world"] == 1}
        md.append("\n## DDP training on 2 GPUs (same per-GPU batch as the 1-GPU baseline)\n")
        if rows:
            r0 = rows[0]
            md.append(f"Model: {r0['params_m']}M parameters, {r0['batch_per_gpu']}×{r0['seq']} tokens per GPU per "
                      f"micro-batch, AMP fp16={r0['amp']}, torch {r0['torch']}, NCCL {r0['nccl']}.\n\n"
                      "- **scaling** = 2-GPU throughput / 1-GPU throughput (ideal 2.0)\n"
                      "- **exposed comm** = step time − 1-GPU step time\n"
                      "- **overlap** = 1 − exposed comm / all-reduce time of the same gradient bytes alone\n")
        out = []
        for r in rows:
            b = base.get(r["accum"])
            exposed = r["step_ms"] - b if (b and r["world"] > 1) else None
            scale = (r["tokens_per_s"] / (r["batch_per_gpu"] * r["seq"] * r["accum"] / b * 1e3)) if b else None
            overlap = (1 - exposed / r["comm_ms"]) if (exposed is not None and r["comm_ms"]) else None
            out.append([r["label"], r["world"], r["bucket_mb"] if r["ddp"] else "–", r["hook"], r["accum"],
                        r["step_ms"], r["tokens_per_s"], f"{scale:.2f}" if scale and r["world"] > 1 else "–",
                        r["comm_ms"] if r["comm_ms"] else "–", f"{exposed:.1f}" if exposed is not None else "–",
                        f"{max(0.0, overlap) * 100:.0f}%" if overlap is not None else "–", r["in_sync"], r["peak_gb"]])
        md.append(table(["run", "GPUs", "bucket MB", "hook", "accum", "step ms", "tokens/s", "scaling",
                         "all-reduce alone ms", "exposed comm ms", "overlap", "replicas identical", "peak GB"], out))

    open(f"{R}/SUMMARY.md", "w").write("\n".join(md))
    print("wrote", f"{R}/SUMMARY.md")


if __name__ == "__main__":
    main()
