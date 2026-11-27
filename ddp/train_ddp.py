"""Data-parallel training of a GPT-style transformer with PyTorch DDP over NCCL.

One run = one configuration; scripts/run_kaggle.sh sweeps them. Rank 0 appends one JSON line to --out.

  torchrun --nproc_per_node=2 ddp/train_ddp.py --bucket-mb 25 --out results/ddp.jsonl
  torchrun --nproc_per_node=1 ddp/train_ddp.py --no-ddp --out results/ddp.jsonl   # single-GPU baseline

Measured per configuration:
  step_ms       time per optimizer step (forward + backward + gradient all-reduce + optimizer)
  comm_ms       time of an all-reduce of the same number of gradient bytes on its own, without compute
  in_sync       after training, every parameter is bit-identical on every rank
"""
import argparse
import contextlib
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP


class GPT(nn.Module):
    def __init__(self, vocab, d, layers, heads, seq):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(seq, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("mask", torch.triu(torch.full((seq, seq), float("-inf")), 1), persistent=False)

    def forward(self, x):
        h = self.tok(x) + self.pos[: x.shape[1]]
        h = self.blocks(h, mask=self.mask[: x.shape[1], : x.shape[1]], is_causal=True)
        return self.head(self.norm(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=8, help="sequences per GPU per micro-batch")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (no_sync on all but last)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--bucket-mb", type=float, default=25.0)
    ap.add_argument("--hook", choices=["none", "fp16"], default="none")
    ap.add_argument("--no-ddp", action="store_true", help="plain single-GPU training (baseline)")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="results/ddp.jsonl")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(0)  # identical initial weights on every rank

    model = GPT(a.vocab, a.d, a.layers, a.heads, a.seq).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    if not a.no_ddp:
        model = DDP(model, device_ids=[local], bucket_cap_mb=a.bucket_mb, gradient_as_bucket_view=True)
        if a.hook == "fp16":
            model.register_comm_hook(None, default_hooks.fp16_compress_hook)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(a.amp))
    gen = torch.Generator(device=dev).manual_seed(1234 + rank)  # different data per rank

    def micro(sync):
        x = torch.randint(0, a.vocab, (a.batch, a.seq + 1), device=dev, generator=gen)
        ctx = model.no_sync() if (not sync and not a.no_ddp) else contextlib.nullcontext()
        with ctx:
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(a.amp)):
                logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, a.vocab), x[:, 1:].reshape(-1)) / a.accum
            scaler.scale(loss).backward()
        return loss

    def step():
        for i in range(a.accum):
            loss = micro(sync=(i == a.accum - 1))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=False)
        return loss

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(a.steps):
        loss = step()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) / a.steps * 1e3
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    # Communication alone: all-reduce one flat buffer with the gradient byte count (fp16 when compressed).
    comm_ms = None
    if world > 1:
        buf = torch.zeros(nparams, device=dev, dtype=torch.float16 if a.hook == "fp16" else torch.float32)
        for _ in range(3):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(10):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        comm_ms = (time.perf_counter() - t1) / 10 * 1e3

    # Replicas must stay identical: compare a checksum of every parameter across ranks.
    in_sync = True
    if world > 1:
        with torch.no_grad():
            for p in model.parameters():
                q = p.detach().clone()
                dist.broadcast(q, 0)
                if not torch.equal(q, p.detach()):
                    in_sync = False
        flag = torch.tensor([int(in_sync)], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        in_sync = bool(flag.item())

    if rank == 0:
        tokens = a.batch * a.seq * a.accum * world
        row = dict(label=a.label, world=world, ddp=not a.no_ddp, bucket_mb=a.bucket_mb, hook=a.hook, accum=a.accum,
                   params_m=round(nparams / 1e6, 1), grad_mb=round(nparams * (2 if a.hook == "fp16" else 4) / 2**20, 1),
                   batch_per_gpu=a.batch, seq=a.seq, amp=a.amp, step_ms=round(step_ms, 2),
                   tokens_per_s=round(tokens / step_ms * 1e3), comm_ms=None if comm_ms is None else round(comm_ms, 2),
                   in_sync=in_sync, loss=round(float(loss) * a.accum, 4), peak_gb=round(peak_gb, 2),
                   torch=torch.__version__, nccl=".".join(map(str, torch.cuda.nccl.version())))
        print(json.dumps(row))
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
