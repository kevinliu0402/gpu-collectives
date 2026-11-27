// Multi-GPU all-reduce in one process: a hand-written ring all-reduce (reduce-scatter + all-gather over
// cudaMemcpyPeerAsync, chunked and pipelined across a copy stream and a reduce stream per GPU), a naive
// reduce-to-root + broadcast baseline, and NCCL's ncclAllReduce, on the same buffers.
//
// Also measures the link itself (peer copies one way and both ways, pinned host<->device) so the all-reduce
// numbers can be compared with what the hardware can move.
//
//   ./bin/allreduce_bench --out results          (uses every visible GPU, needs at least 2)
//
// Bandwidth follows nccl-tests: algbw = bytes / time, busbw = algbw * 2(n-1)/n for all-reduce.
#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CK(x)                                                                                          \
  do {                                                                                                 \
    cudaError_t e_ = (x);                                                                              \
    if (e_ != cudaSuccess) {                                                                           \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));         \
      std::exit(1);                                                                                    \
    }                                                                                                  \
  } while (0)
#define NK(x)                                                                                          \
  do {                                                                                                 \
    ncclResult_t r_ = (x);                                                                             \
    if (r_ != ncclSuccess) {                                                                           \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, ncclGetErrorString(r_));         \
      std::exit(1);                                                                                    \
    }                                                                                                  \
  } while (0)

__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) dst[i] += src[i];
}

__global__ void fill_kernel(float* p, size_t n, int rank) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  // small integers, so sums over ranks are exact in FP32
  for (; i < n; i += stride) p[i] = (float)((i * 7 + 3 * rank) % 1000) + (float)rank;
}

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Comm {
  int n = 0;
  size_t max_count = 0;  // floats per rank
  size_t chunk = 0;      // floats per pipelined chunk
  int slots = 4;         // staging buffers per GPU for incoming chunks
  int max_chunks = 0;    // chunks per segment for max_count
  std::vector<int> dev;
  std::vector<float*> data, tmp;
  std::vector<cudaStream_t> cp, rd;  // incoming copies, reductions
  // per rank: "chunk (segment s, chunk c) of my buffer holds its latest value"
  std::vector<std::vector<cudaEvent_t>> ready;
  std::vector<std::vector<char>> ready_set;
  std::vector<std::vector<cudaEvent_t>> copy_done, slot_free;
  std::vector<std::vector<char>> slot_used;
  std::vector<long> slot_counter;
  std::vector<cudaEvent_t> bar_cp, bar_rd;
  std::vector<ncclComm_t> nccl;
  int blocks = 0;
};

static cudaEvent_t mk_event(int d) {
  CK(cudaSetDevice(d));
  cudaEvent_t e;
  CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  return e;
}

static void setup(Comm& c, int n, size_t max_count, size_t chunk) {
  c.n = n;
  c.max_count = max_count;
  for (int r = 0; r < n; ++r) c.dev.push_back(r);
  c.data.resize(n);
  c.tmp.resize(n);
  c.cp.resize(n);
  c.rd.resize(n);
  c.ready.resize(n);
  c.ready_set.resize(n);
  c.copy_done.resize(n);
  c.slot_free.resize(n);
  c.slot_used.resize(n);
  c.slot_counter.assign(n, 0);
  for (int r = 0; r < n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaMalloc(&c.data[r], max_count * sizeof(float)));
    CK(cudaStreamCreateWithFlags(&c.cp[r], cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&c.rd[r], cudaStreamNonBlocking));
    c.bar_cp.push_back(mk_event(c.dev[r]));
    c.bar_rd.push_back(mk_event(c.dev[r]));
    for (int q = 0; q < n; ++q) {
      if (q == r) continue;
      int can = 0;
      CK(cudaDeviceCanAccessPeer(&can, c.dev[r], c.dev[q]));
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(c.dev[q], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        cudaGetLastError();
      }
    }
  }
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  c.blocks = p.multiProcessorCount * 4;
  c.nccl.resize(n);
  NK(ncclCommInitAll(c.nccl.data(), n, c.dev.data()));
  c.chunk = 0;
  (void)chunk;
}

// (Re)size the staging buffers and per-chunk events for a chunk size; chunk == 0 means one chunk per segment.
static void set_chunk(Comm& c, size_t chunk) {
  size_t seg = (c.max_count + c.n - 1) / c.n;
  if (chunk == 0 || chunk > seg) chunk = seg;
  if (chunk == c.chunk) return;
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaDeviceSynchronize());
    if (c.tmp[r]) CK(cudaFree(c.tmp[r]));
    for (auto e : c.ready[r]) CK(cudaEventDestroy(e));
    for (auto e : c.copy_done[r]) CK(cudaEventDestroy(e));
    for (auto e : c.slot_free[r]) CK(cudaEventDestroy(e));
    c.ready[r].clear();
    c.copy_done[r].clear();
    c.slot_free[r].clear();
  }
  c.chunk = chunk;
  c.max_chunks = (int)((seg + chunk - 1) / chunk);
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaMalloc(&c.tmp[r], (size_t)c.slots * chunk * sizeof(float)));
    for (int i = 0; i < c.n * c.max_chunks; ++i) c.ready[r].push_back(mk_event(c.dev[r]));
    for (int i = 0; i < c.slots; ++i) {
      c.copy_done[r].push_back(mk_event(c.dev[r]));
      c.slot_free[r].push_back(mk_event(c.dev[r]));
    }
  }
}

// Every stream of every GPU waits for all work issued so far on every stream (cheap, all on device).
static void barrier(Comm& c) {
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaEventRecord(c.bar_cp[r], c.cp[r]));
    CK(cudaEventRecord(c.bar_rd[r], c.rd[r]));
  }
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    for (int q = 0; q < c.n; ++q) {
      for (auto s : {c.cp[r], c.rd[r]}) {
        CK(cudaStreamWaitEvent(s, c.bar_cp[q], 0));
        CK(cudaStreamWaitEvent(s, c.bar_rd[q], 0));
      }
    }
  }
}

static void sync_all(Comm& c) {
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaDeviceSynchronize());
  }
}

static void reset_flags(Comm& c) {
  for (int r = 0; r < c.n; ++r) {
    c.ready_set[r].assign(c.n * c.max_chunks, 0);
    c.slot_used[r].assign(c.slots, 0);
  }
}

// Receive chunk [off, off+len) of `src`'s buffer into rank r: either reduce it into r's buffer
// (reduce-scatter) or copy it straight in (all-gather). `idx` names the (segment, chunk) for the events.
static void recv_chunk(Comm& c, int r, int src, size_t off, size_t len, int idx, bool reduce) {
  CK(cudaSetDevice(c.dev[r]));
  if (c.ready_set[src][idx]) CK(cudaStreamWaitEvent(c.cp[r], c.ready[src][idx], 0));
  if (!reduce) {
    CK(cudaMemcpyPeerAsync(c.data[r] + off, c.dev[r], c.data[src] + off, c.dev[src], len * sizeof(float), c.cp[r]));
    CK(cudaEventRecord(c.ready[r][idx], c.cp[r]));
    c.ready_set[r][idx] = 1;
    return;
  }
  int slot = (int)(c.slot_counter[r]++ % c.slots);
  float* buf = c.tmp[r] + (size_t)slot * c.chunk;
  if (c.slot_used[r][slot]) CK(cudaStreamWaitEvent(c.cp[r], c.slot_free[r][slot], 0));
  CK(cudaMemcpyPeerAsync(buf, c.dev[r], c.data[src] + off, c.dev[src], len * sizeof(float), c.cp[r]));
  CK(cudaEventRecord(c.copy_done[r][slot], c.cp[r]));
  CK(cudaStreamWaitEvent(c.rd[r], c.copy_done[r][slot], 0));
  int blocks = (int)std::min<size_t>(c.blocks, (len + 255) / 256);
  add_kernel<<<std::max(blocks, 1), 256, 0, c.rd[r]>>>(c.data[r] + off, buf, len);
  CK(cudaGetLastError());
  CK(cudaEventRecord(c.slot_free[r][slot], c.rd[r]));
  c.slot_used[r][slot] = 1;
  CK(cudaEventRecord(c.ready[r][idx], c.rd[r]));
  c.ready_set[r][idx] = 1;
}

// Ring all-reduce. Segment s = [s*seg, (s+1)*seg). Reduce-scatter: at step t rank r receives segment
// (r-1-t) mod n from rank r-1 and adds it in; after n-1 steps rank r owns the full sum of segment (r+1) mod n.
// All-gather: at step t rank r receives segment (r-t) mod n from rank r-1 and copies it in.
static void ring_allreduce(Comm& c, size_t count) {
  int n = c.n;
  size_t seg = (count + n - 1) / n;
  barrier(c);
  reset_flags(c);
  for (int phase = 0; phase < 2; ++phase) {
    bool reduce = phase == 0;
    for (int t = 0; t < n - 1; ++t) {
      for (int r = 0; r < n; ++r) {
        int src = (r - 1 + n) % n;
        int s = reduce ? ((r - 1 - t) % n + n) % n : ((r - t) % n + n) % n;
        size_t lo = std::min(count, (size_t)s * seg), hi = std::min(count, (size_t)(s + 1) * seg);
        int ci = 0;
        for (size_t off = lo; off < hi; off += c.chunk, ++ci)
          recv_chunk(c, r, src, off, std::min(c.chunk, hi - off), s * c.max_chunks + ci, reduce);
      }
    }
  }
}

// Naive baseline: every rank's buffer is pulled into rank 0 and added, then rank 0 is copied back out.
static void naive_allreduce(Comm& c, size_t count) {
  int n = c.n;
  barrier(c);
  reset_flags(c);
  // reuse the chunk machinery with "segment 0" covering the whole buffer when chunk >= count
  for (int q = 1; q < n; ++q) {
    int ci = 0;
    for (size_t off = 0; off < count; off += c.chunk, ++ci) {
      int idx = ci % (c.n * c.max_chunks);
      recv_chunk(c, 0, q, off, std::min(c.chunk, count - off), idx, true);
    }
  }
  for (int q = 1; q < n; ++q) {
    int ci = 0;
    for (size_t off = 0; off < count; off += c.chunk, ++ci) {
      int idx = ci % (c.n * c.max_chunks);
      recv_chunk(c, q, 0, off, std::min(c.chunk, count - off), idx, false);
    }
  }
}

static void nccl_allreduce(Comm& c, size_t count) {
  NK(ncclGroupStart());
  for (int r = 0; r < c.n; ++r)
    NK(ncclAllReduce(c.data[r], c.data[r], count, ncclFloat, ncclSum, c.nccl[r], c.rd[r]));
  NK(ncclGroupEnd());
}

static void fill(Comm& c, size_t count) {
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    fill_kernel<<<c.blocks, 256>>>(c.data[r], count, r);
    CK(cudaGetLastError());
  }
  sync_all(c);
}

static void zero(Comm& c, size_t count) {
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaMemset(c.data[r], 0, count * sizeof(float)));
  }
  sync_all(c);
}

// Exact check: every rank must hold sum_q fill(i, q).
static long check(Comm& c, size_t count) {
  std::vector<float> h(count);
  long bad = 0;
  for (int r = 0; r < c.n; ++r) {
    CK(cudaSetDevice(c.dev[r]));
    CK(cudaMemcpy(h.data(), c.data[r], count * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      float want = 0;
      for (int q = 0; q < c.n; ++q) want += (float)((i * 7 + 3 * q) % 1000) + (float)q;
      if (h[i] != want) ++bad;
    }
  }
  return bad;
}

using Fn = std::function<void(Comm&, size_t)>;

static double time_op(Comm& c, const Fn& f, size_t count, int iters) {
  for (int i = 0; i < 3; ++i) f(c, count);
  sync_all(c);
  double t0 = now_s();
  for (int i = 0; i < iters; ++i) f(c, count);
  sync_all(c);
  return (now_s() - t0) / iters;
}

static double copy_bw(int a, int b, size_t bytes, bool both, int iters) {
  float *pa, *pb, *qa, *qb;
  cudaStream_t sa, sb;
  CK(cudaSetDevice(a));
  CK(cudaMalloc(&pa, bytes));
  CK(cudaMalloc(&qa, bytes));
  CK(cudaStreamCreate(&sa));
  CK(cudaSetDevice(b));
  CK(cudaMalloc(&pb, bytes));
  CK(cudaMalloc(&qb, bytes));
  CK(cudaStreamCreate(&sb));
  auto go = [&]() {
    CK(cudaMemcpyPeerAsync(pb, b, pa, a, bytes, sb));  // a -> b
    if (both) CK(cudaMemcpyPeerAsync(qa, a, qb, b, bytes, sa));  // b -> a
  };
  go();
  CK(cudaStreamSynchronize(sa));
  CK(cudaStreamSynchronize(sb));
  double t0 = now_s();
  for (int i = 0; i < iters; ++i) go();
  CK(cudaStreamSynchronize(sa));
  CK(cudaStreamSynchronize(sb));
  double t = (now_s() - t0) / iters;
  CK(cudaFree(pa));
  CK(cudaFree(qa));
  CK(cudaFree(pb));
  CK(cudaFree(qb));
  return (both ? 2.0 : 1.0) * bytes / t / 1e9;
}

static double host_bw(int d, size_t bytes, bool h2d, int iters) {
  CK(cudaSetDevice(d));
  void *h, *g;
  CK(cudaMallocHost(&h, bytes));
  CK(cudaMalloc(&g, bytes));
  auto go = [&]() {
    if (h2d) CK(cudaMemcpy(g, h, bytes, cudaMemcpyHostToDevice));
    else CK(cudaMemcpy(h, g, bytes, cudaMemcpyDeviceToHost));
  };
  go();
  double t0 = now_s();
  for (int i = 0; i < iters; ++i) go();
  double t = (now_s() - t0) / iters;
  CK(cudaFreeHost(h));
  CK(cudaFree(g));
  return bytes / t / 1e9;
}

int main(int argc, char** argv) {
  std::string out = "results";
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
  int n = 0;
  CK(cudaGetDeviceCount(&n));
  if (n < 2) {
    std::fprintf(stderr, "need at least 2 GPUs, found %d\n", n);
    return 2;
  }
  int nv = 0;
  ncclGetVersion(&nv);
  std::printf("%d GPUs, NCCL %d\n", n, nv);
  for (int d = 0; d < n; ++d) {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, d));
    std::printf("  GPU %d: %s, %d SMs, PCI %02x:%02x\n", d, p.name, p.multiProcessorCount, p.pciBusID, p.pciDeviceID);
  }

  // ---------------- link characterization
  FILE* fl = std::fopen((out + "/link.csv").c_str(), "w");
  std::fprintf(fl, "test,src,dst,bytes,gbps\n");
  size_t lb = 256ull << 20;
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b) {
      if (a == b) continue;
      int can = 0;
      CK(cudaDeviceCanAccessPeer(&can, a, b));
      double one = copy_bw(a, b, lb, false, 10);
      std::printf("peer access %d->%d: %s   peer copy %.2f GB/s\n", a, b, can ? "yes" : "no", one);
      std::fprintf(fl, "peer_access,%d,%d,0,%d\n", a, b, can);
      std::fprintf(fl, "peer_copy_one_way,%d,%d,%zu,%.3f\n", a, b, lb, one);
      if (a < b) {
        double two = copy_bw(a, b, lb, true, 10);
        std::printf("peer copy both ways %d<->%d: %.2f GB/s total\n", a, b, two);
        std::fprintf(fl, "peer_copy_both_ways,%d,%d,%zu,%.3f\n", a, b, lb, two);
      }
    }
  for (int d = 0; d < n; ++d) {
    double h2d = host_bw(d, lb, true, 10), d2h = host_bw(d, lb, false, 10);
    std::printf("GPU %d pinned H2D %.2f GB/s, D2H %.2f GB/s\n", d, h2d, d2h);
    std::fprintf(fl, "pinned_h2d,host,%d,%zu,%.3f\npinned_d2h,%d,host,%zu,%.3f\n", d, lb, h2d, d, lb, d2h);
  }
  std::fclose(fl);

  size_t max_count = 64ull << 20;  // 256 MB of floats per GPU
  Comm c;
  setup(c, n, max_count, 0);
  const size_t kChunk = 256 * 1024;  // 1 MB chunks by default

  std::vector<std::pair<std::string, Fn>> algos = {
      {"ring", ring_allreduce}, {"naive", naive_allreduce}, {"nccl", nccl_allreduce}};

  // ---------------- correctness, including sizes that do not divide evenly
  long total_bad = 0;
  std::vector<size_t> sizes_ok = {1, 2, 3, 1000, 4097, 262145, 1000003, (size_t)(16 << 20) + 5};
  for (size_t chunk : {kChunk, (size_t)1000, (size_t)0}) {
    set_chunk(c, chunk);
    for (auto& a : algos) {
      if (a.first == "nccl" && chunk != kChunk) continue;
      for (size_t cnt : sizes_ok) {
        if (chunk == 1000 && cnt > 1000003) continue;  // tiny chunks: keep the launch count reasonable
        fill(c, cnt);
        a.second(c, cnt);
        sync_all(c);
        long bad = check(c, cnt);
        total_bad += bad;
        if (bad) std::printf("FAIL %s count=%zu chunk=%zu: %ld wrong\n", a.first.c_str(), cnt, c.chunk, bad);
      }
    }
  }
  std::printf("correctness: %ld wrong values across all algorithms, sizes and chunk sizes\n", total_bad);

  // ---------------- message-size sweep
  set_chunk(c, kChunk);
  FILE* fs = std::fopen((out + "/allreduce_sizes.csv").c_str(), "w");
  std::fprintf(fs, "algo,gpus,bytes,us,algbw_gbps,busbw_gbps\n");
  std::printf("\n%12s %10s %10s %10s   (busbw GB/s; time in us)\n", "bytes", "ring", "naive", "nccl");
  for (size_t bytes = 8; bytes <= (max_count * 4); bytes *= 2) {
    size_t cnt = std::max<size_t>(bytes / 4, 1);
    int iters = (int)std::clamp<double>(4e9 / (double)bytes, 10, 500);
    std::printf("%12zu", cnt * 4);
    for (auto& a : algos) {
      zero(c, cnt);
      double t = time_op(c, a.second, cnt, iters);
      double alg = cnt * 4.0 / t / 1e9, bus = alg * 2.0 * (n - 1) / n;
      std::fprintf(fs, "%s,%d,%zu,%.3f,%.4f,%.4f\n", a.first.c_str(), n, cnt * 4, t * 1e6, alg, bus);
      std::printf(" %6.2f/%-7.0f", bus, t * 1e6);
    }
    std::printf("\n");
  }
  std::fclose(fs);

  // ---------------- pipelining: chunk size for the ring at 64 MB and 256 MB
  FILE* fc = std::fopen((out + "/ring_chunks.csv").c_str(), "w");
  std::fprintf(fc, "bytes,chunk_bytes,us,busbw_gbps\n");
  for (size_t cnt : {(size_t)(16 << 20), max_count}) {
    for (size_t ch : {(size_t)16 << 10, (size_t)64 << 10, (size_t)256 << 10, (size_t)1 << 20, (size_t)4 << 20, (size_t)0}) {
      set_chunk(c, ch);
      zero(c, cnt);
      double t = time_op(c, ring_allreduce, cnt, 10);
      double bus = cnt * 4.0 / t / 1e9 * 2.0 * (n - 1) / n;
      std::fprintf(fc, "%zu,%zu,%.3f,%.4f\n", cnt * 4, c.chunk * 4, t * 1e6, bus);
      std::printf("ring %4zu MB, chunk %8zu KB: %.2f GB/s busbw\n", cnt * 4 >> 20, c.chunk * 4 >> 10, bus);
    }
  }
  std::fclose(fc);
  std::printf("exit %s\n", total_bad ? "FAIL" : "OK");
  return total_bad ? 1 : 0;
}
