# gpu-collectives

A hand-written multi-GPU ring all-reduce in CUDA, compared with NCCL and a naive baseline, plus a PyTorch DDP
study of how gradient bucketing, FP16 compression and gradient accumulation affect scaling. All numbers below
were measured on Kaggle's free 2× Tesla T4 machine (2026-11-27).

## What is here

| path | what it does |
|---|---|
| `src/allreduce_bench.cu` | Single-process, all visible GPUs. **Ring all-reduce** (reduce-scatter + all-gather over `cudaMemcpyPeerAsync`), chunked and pipelined with a copy stream and a reduce stream per GPU, 4 staging slots, and per-chunk CUDA events for ordering. Also a **naive** reduce-to-rank-0 + broadcast, and **NCCL** `ncclAllReduce` on the same buffers. Measures link bandwidth, checks results exactly, sweeps message size (8 B–256 MB) and ring chunk size. |
| `tools/check_schedule.py` | CPU model of the exact CUDA issue order (streams, event records/waits). Uses vector clocks to prove every conflicting pair of copies/kernels is ordered (no races), and checks the final sums. Covers 2–5 GPUs and uneven sizes. |
| `ddp/train_ddp.py` | 117.8M-parameter GPT-style transformer trained with `DistributedDataParallel` over NCCL (AMP fp16, fused AdamW). Knobs: `bucket_cap_mb`, `fp16_compress_hook`, `no_sync` gradient accumulation. Records step time, the all-reduce time of the same gradient bytes alone, and whether replicas stay bit-identical. |
| `scripts/run_all.sh` | Environment and topology dump, build, benchmark, DDP sweep, summary. |
| `tools/summarize.py` | Turns `results/` into `SUMMARY.md`. |
| `results/` | Measured data: `run1/` (first full run), `run2/` (repeats and checks). |

```bash
python3 tools/check_schedule.py        # CPU-only schedule check
bash scripts/run_all.sh                # on a machine with 2+ NVIDIA GPUs
```

## Correctness

- **Schedule model:** 224 cases (ring and naive, 2–5 GPUs, counts 1–64, chunks 1/3/4/whole), with 0 races and 0 wrong sums.
  - The model's sensitivity was checked by mutation. Deleting the slot-reuse wait gives 87 failures; deleting the copy-done wait or the chunk-ready wait gives 224 failures each.
- **On the GPUs:** every algorithm returns exactly the right sums on both runs, with 0 wrong values. Sizes tested were 1, 2, 3, 1000, 4097, 262145, 1000003 and 16M+5 floats, with chunks of 1 MB, 4000 B and a whole segment.
- **DDP:** after training, all parameters are bit-identical across ranks in every DDP run (32 runs).

## Machine

- **GPUs:** 2× Tesla T4 (sm_75, 40 SMs). They connect through the PCIe host bridge (`nvidia-smi topo`: PHB); the host has 4 vCPUs.
- **No peer-to-peer:** `cudaDeviceCanAccessPeer` is 0 in both directions, so peer copies are staged through host memory.
- **NCCL** (`NCCL_DEBUG=INFO`) picks `via SHM/direct/direct`, with 2 channels and rings 0→1→0. No InfiniBand device.
- **Software:** CUDA 13.0, PyTorch 2.11.0, NCCL 2.28.9 for PyTorch; the C++ benchmark links the system NCCL 2.28.3.

| link (256 MB transfers) | GB/s |
|---|---|
| GPU0→GPU1 peer copy | 11.39 |
| GPU1→GPU0 peer copy | 11.47 |
| both directions at once (total) | 18.97 |
| pinned host→device / device→host | 12.3 / 13.1 |

## All-reduce results (2 GPUs, bus bandwidth as in nccl-tests)

For 2 GPUs, bus bandwidth equals algorithm bandwidth: busbw = algbw · 2(n−1)/n.

**Large messages.** The ring is shown with its default 1 MB chunks and with tuned 16 MB chunks. The two runs ran in the same session:

| message | ring, 1 MB chunks | ring, 16 MB chunks | naive | NCCL (default) | NCCL, `NCCL_BUFFSIZE=16MB` |
|---|---|---|---|---|---|
| 64 MB | 5.66 / 5.11 | **9.08 / 8.89** | 5.41 / 4.98 | 7.07 / 6.68 | 6.77 |
| 256 MB | 5.46 / 5.10 | **9.11 / 8.91** | 5.46 / 5.02 | 7.10 / 6.71 | 6.78 |

(Cells with two values show run 1 / run 2, in GB/s.)

- **With 16 MB chunks the ring is 1.28–1.33× faster than NCCL at 64–256 MB.** Raising NCCL's buffer to 16 MB only moves it from 6.68 to 6.78 GB/s, so the gap is not a buffer-size setting.
- **The ring is close to the hardware limit.** For 2 GPUs, each GPU must send the full buffer once (half in reduce-scatter, half in all-gather) while also receiving. The bound is therefore the per-direction rate when both directions run at once: 18.97 / 2 = 9.49 GB/s. The ring reaches 9.11 GB/s, which is **94–96% of that bound**.
- **Chunk size is the main tuning knob for the ring.** At 256 MB, bus bandwidth rises with chunk size and peaks at 16 MB, with a slight drop at whole-segment chunks:

  | chunk | 64 KB | 256 KB | 1 MB | 4 MB | 16 MB | whole segment |
  |---|---|---|---|---|---|---|
  | busbw (GB/s) | 1.31 | 3.76 | 5.65 | 8.09 | 9.11 | 8.92 |

  Each chunk costs a `cudaMemcpyPeerAsync`, an add-kernel launch and four event operations. Small chunks are therefore dominated by per-operation overhead.
- **Small messages: NCCL wins clearly.** At 8 B–8 KB NCCL takes 17–26 µs per all-reduce, against 56–84 µs for the ring and 57–61 µs for the naive version. Those two pay for host-issued copies, kernel launches and events; NCCL runs one persistent kernel per GPU.
- **Naive vs ring:** the naive version reaches 57–77% of the ring's bandwidth at 256 KB–4 MB. At 256 MB they tie at 5.46 GB/s. Naive moves the data one direction at a time (pull into GPU 0, then copy back), so its ceiling is 11.4 / 2 ≈ 5.7 GB/s. The ring with 1 MB chunks lands at the same level for a different reason, per-chunk overhead, and its 16 MB-chunk version goes well past it.

## DDP results (117.8M parameters, 8×256 tokens per GPU, AMP fp16)

Each configuration ran 3 times, interleaved, with 30 timed steps per run; the table shows medians.

- Run-to-run spread was about 10%, because the whole machine slowed between repetitions. Compare rows by their medians, not single runs.
- "All-reduce alone" is NCCL all-reducing the same 449 MB of FP32 gradients (or 225 MB in FP16) with no compute running: 61.1 ms, which is 7.7 GB/s.
- **Control:** two GPUs training independently with no gradient sync took 122.87 ms per step, against 122.62 ms for one GPU. Running two processes at once costs nothing measurable, so the extra DDP time is communication.

| configuration | step ms | scaling vs 1 GPU | exposed comm ms | overlap |
|---|---|---|---|---|
| 1 GPU | 122.62 | – | – | – |
| DDP, 1 MB buckets | 146.81 | **1.67×** | 23.9 | 61% |
| DDP, 5 MB buckets | 148.65 | 1.65× | 25.8 | 58% |
| DDP, 25 MB buckets (PyTorch default) | 153.22 | 1.60× | 30.3 | 50% |
| DDP, 100 MB buckets | 162.75 | 1.51× | 39.9 | 35% |
| DDP, 1000 MB (one bucket) | 197.25 | 1.24× | 74.4 | none |
| DDP, 25 MB + `fp16_compress_hook` | 153.58 | 1.60× | 30.7 | – |

How the columns are defined:
- **scaling** = 2 × (1-GPU step time) ÷ (DDP step time).
- **exposed comm** = DDP step time − independent 2-GPU step time.
- **overlap** = 1 − exposed ÷ all-reduce time alone.

What the table shows:
- **Smaller buckets overlap more communication with backward compute.** With one 1000 MB bucket nothing overlaps: the exposed time (74 ms) is larger than the all-reduce alone (61 ms). With 1 MB buckets 61% is hidden and scaling rises from 1.24× to 1.67×.
- **FP16 gradient compression halves the communication time but does not speed up the step.** The all-reduce alone drops from 61.1 to 30.6 ms, yet the step time is the same as without the hook (153.6 vs 153.2 ms). The exposed time (30.7 ms) about equals the whole compressed all-reduce, so the hook's cast/copy work and its ordering hid none of it in this setup.
- **Gradient accumulation (4 micro-batches, `no_sync` on the first 3) did not improve scaling here: 1.64×.** The exposed time was 103 ms (median of 3) against 61 ms for the all-reduce alone. Two earlier repeats measured 41 and 43 ms, so the run-to-run spread is large, and I have not explained the difference. Treat this row as unresolved.

## Notes and limits

- **Two GPUs only, and no peer-to-peer access.** On NVLink or P2P-capable PCIe, and with more GPUs, the relative results can differ. The ring code supports any GPU count, but on hardware it was only run with 2; 3–5 GPUs were checked in the CPU schedule model.
- **The ring has only been benchmarked, not tuned for latency.** It issues every copy and kernel from the host, so small messages are launch-bound.
- **How the result files were produced.** `results/run1/` was transcribed from the notebook's printed output: bus bandwidth to 2 decimals, times to whole µs. In `ring_chunks.csv`, the time column is empty for that run. `results/run2/` holds the repeat-run values exactly as printed.
