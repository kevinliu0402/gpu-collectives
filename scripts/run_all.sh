#!/usr/bin/env bash
# Runs the whole study on a machine with 2+ NVIDIA GPUs (written for Kaggle's free 2x T4):
# environment and topology, the CUDA/NCCL all-reduce benchmark, the DDP sweep, and the summary.
# Usage (from the repo root): bash scripts/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results
mkdir -p "$OUT" bin
rm -f "$OUT"/ddp.jsonl "$OUT"/nccl_debug.*.txt
status=0

{
  nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,clocks.max.sm --format=csv,noheader
  echo "--- nvidia-smi topo -m"
  nvidia-smi topo -m
  nvcc --version | tail -1
  python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| NCCL', '.'.join(map(str, torch.cuda.nccl.version())))"
} 2>&1 | tee "$OUT/env.txt"

# NCCL for the C++ benchmark: the system copy if there is one, else the wheel PyTorch itself loads.
if [ -f /usr/include/nccl.h ]; then
  NCCL_FLAGS="-lnccl"
else
  ND=$(python -c "import nvidia.nccl, os; print(list(nvidia.nccl.__path__)[0])")
  NCCL_FLAGS="-I$ND/include $ND/lib/libnccl.so.2 -Xlinker -rpath=$ND/lib"
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
echo "== build (sm_$CAP, $NCCL_FLAGS)"
nvcc -O3 -std=c++17 -arch=sm_$CAP src/allreduce_bench.cu -o bin/allreduce_bench $NCCL_FLAGS || status=1

echo "== all-reduce benchmark"
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH NCCL_DEBUG_FILE=$PWD/$OUT/nccl_debug.%p.txt \
  ./bin/allreduce_bench --out "$OUT" 2>&1 | tee "$OUT/allreduce_log.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

echo "== DDP sweep"
run() { torchrun --standalone --nproc_per_node="$1" ddp/train_ddp.py --out "$OUT/ddp.jsonl" "${@:2}" 2>&1 \
          | grep -v "^W.*OMP_NUM_THREADS\|^\*\*\*\*" | tail -3; [ "${PIPESTATUS[0]}" -eq 0 ] || status=1; }
run 1 --no-ddp --label single
run 1 --no-ddp --accum 4 --label single_accum4
for b in 1 5 25 100 1000; do run 2 --bucket-mb $b --label "ddp_bucket$b"; done
run 2 --bucket-mb 25 --hook fp16 --label ddp_fp16
run 2 --bucket-mb 25 --accum 4 --label ddp_accum4

python tools/summarize.py --results "$OUT" || status=1
echo "exit status $status"
exit $status
