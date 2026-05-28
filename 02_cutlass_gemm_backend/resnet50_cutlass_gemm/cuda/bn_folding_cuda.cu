// file: bn_folding_cuda.cu
// CUDA kernels for BatchNorm folding into Conv layers and fused Conv+ReLU operations
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

namespace py = pybind11;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK((x).scalar_type() == at::ScalarType::Float, #x " must be float32")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FLOAT(x)

// Verbose logging guard — define BN_FOLDING_VERBOSE=1 at compile time to enable
#ifndef BN_FOLDING_VERBOSE
#define BN_FOLDING_VERBOSE 0
#endif
#if BN_FOLDING_VERBOSE
#define BF_LOG(...) TORCH_WARN(__VA_ARGS__)
#else
#define BF_LOG(...) ((void)0)
#endif

static inline void cuda_check_last_error(const char* msg) {
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, msg, ": CUDA error: ", cudaGetErrorString(err));
}

// =======================================================
// 1) Version A: Correctness-first naive Conv (folded BN) + ReLU
//    - No shared memory, no syncthreads
//    - Works for any K, stride, padding
// =======================================================
__global__ void conv_relu_forward_naive_kernel(
    const float* __restrict__ input,   // [N, Cin, Hin, Win]
    const float* __restrict__ weight,  // [Cout, Cin, K, K] (folded)
    const float* __restrict__ bias,    // [Cout] (folded)
    float* __restrict__ output,        // [N, Cout, Hout, Wout]
    int N, int Cin, int Cout,
    int Hin, int Win,
    int Hout, int Wout,
    int K, int stride, int padding,
    int apply_relu
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * Cout * Hout * Wout;
  if (idx >= total) return;

  int w_out = idx % Wout;
  int h_out = (idx / Wout) % Hout;
  int c_out = (idx / (Wout * Hout)) % Cout;
  int n     = idx / (Wout * Hout * Cout);

  float acc = 0.0f;

  // Convolution: sum_{c_in, kh, kw} input * weight
  for (int c_in = 0; c_in < Cin; ++c_in) {
    const float* w_base = weight + ((c_out * Cin + c_in) * K * K);
    for (int kh = 0; kh < K; ++kh) {
      int h_in = h_out * stride - padding + kh;
      if ((unsigned)h_in >= (unsigned)Hin) continue;
      for (int kw = 0; kw < K; ++kw) {
        int w_in = w_out * stride - padding + kw;
        if ((unsigned)w_in >= (unsigned)Win) continue;

        int in_idx = ((n * Cin + c_in) * Hin + h_in) * Win + w_in;
        float x = input[in_idx];
        float w = w_base[kh * K + kw];
        acc = fmaf(x, w, acc);
      }
    }
  }

  acc += bias[c_out];
  if (apply_relu) acc = fmaxf(acc, 0.0f);
  output[idx] = acc;
}

// =======================================================
// 2) Version B: Tiled Conv (folded BN) + ReLU
//    — template<int TK, bool WSTAGE, int KSIZE>
//
// 핵심 최적화:
// (1) TK Cout grouping: input tile을 TK개 output channel이 공유
//     → input global load가 TK배 줄어듦 (가장 큰 성능 요인)
// (2) 단일 버퍼: double-buffer 제거 → smem 절반 → occupancy 향상
// (3) __ldg(): read-only data cache 활용 → global mem latency 감소
// (4) Cin chunking (TC): sync 횟수 = Cin/TC (×2 → ×1 per chunk)
// (5) KSIZE compile-time: kh/kw 루프 완전 언롤 → K=1이면 루프 자체 제거
// (6) TC per-(K,stride) 선택: chunk 반복 최소화 vs occupancy 밸런스
//
// Template parameters:
//   TK      — 4 or 8: Cout channels per block (8 is K=1 only)
//   WSTAGE  — true:  weight → shared mem (classic tiling)
//             false: weight → __ldg from global (K=1: 캐시 활용 유리)
//   KSIZE   — 1 or 3: compile-time kernel size (kh/kw 루프 완전 언롤)
//             ResNet은 사실상 K=1/K=3만 사용 → 핵심 2경로
//   TC      — Cin chunk size, auto per (K, stride):
//             K=1, stride≥2 → 8  (smem 절약 + stride 큰 경우 tile_in 커짐)
//             K=1, stride=1 → 16 (tile_in 작고 compute 단순 → chunk 반복 최소화)
//             K=3, stride≥2 → 2  (smem_in 커서 occupancy 우선)
//             K=3, stride=1 → 4  (균형점)  // 벤치마크용 override 가능
//
// 자동 WSTAGE 선택 (weight_in_smem = -1):
//   K=1, stride==1 && Cin≥128 → WSTAGE=true  (weight reuse 충분 → smem 유리)
//   K=1, 그 외 → WSTAGE=false  (weight footprint 작고 access 규칙적 → L1/L2)
//   K=3 → WSTAGE=true   (9× 더 큰 weight → staging이 대체로 유리)
//   사용자가 override 가능 (벤치마크용)
//
// Shared memory layout:
//   WSTAGE=true:  s_in[TC][tile_elems] + s_w[TK][TC][KSIZE²]
//   WSTAGE=false: s_in[TC][tile_elems] only (weight via L1/L2 cache)
//
// Grid: (spatial_tiles, N, ceil(Cout / TK))
// Block: (TILE_W, TILE_H) = (16, 16) = 256 threads
//
// Fallback → naive when:
//   Hout < TILE_H || Wout < TILE_W  (spatial too small)
//   Cin * K * K < 256               (workload too light for smem overhead)
//   K ∉ {1, 3}                      (미지원 커널 크기)
// =======================================================
#ifndef TILE_H
#define TILE_H 16
#endif
#ifndef TILE_W
#define TILE_W 16
#endif
// Template params: TK (Cout grouping), WSTAGE (weight staging),
//   KSIZE (kernel size), TC (Cin chunk size per layer)

template<int TK, bool WSTAGE, int KSIZE, int TC>
__global__ void conv_relu_forward_tiled_kernel(
    const float* __restrict__ input,   // [N, Cin, Hin, Win]
    const float* __restrict__ weight,  // [Cout, Cin, KSIZE, KSIZE]
    const float* __restrict__ bias,    // [Cout]
    float* __restrict__ output,        // [N, Cout, Hout, Wout]
    int N, int Cin, int Cout,
    int Hin, int Win,
    int Hout, int Wout,
    int stride, int padding,
    int apply_relu
) {
  int tile_id = blockIdx.x;
  int n       = blockIdx.y;
  int k_group = blockIdx.z;          // which group of TK output channels
  int c_out0  = k_group * TK;

  if (n >= N) return;

  int tiles_w = (Wout + TILE_W - 1) / TILE_W;
  int tile_y  = tile_id / tiles_w;
  int tile_x  = tile_id % tiles_w;

  int oh0 = tile_y * TILE_H;
  int ow0 = tile_x * TILE_W;

  int th = threadIdx.y;   // [0, TILE_H)
  int tw = threadIdx.x;   // [0, TILE_W)
  int oh = oh0 + th;
  int ow = ow0 + tw;

  int tile_in_h = TILE_H * stride + (KSIZE - 1);
  int tile_in_w = TILE_W * stride + (KSIZE - 1);
  int tile_elems = tile_in_h * tile_in_w;
  constexpr int KK = KSIZE * KSIZE;

  extern __shared__ float smem[];
  float* s_in = smem;                              // [TC][tile_elems]
  float* s_w  = WSTAGE ? (smem + TC * tile_elems) : nullptr;

  // Per-thread accumulators for TK output channels (kept in registers)
  float acc[TK];
  #pragma unroll
  for (int k = 0; k < TK; ++k) acc[k] = 0.0f;

  int lin_tid    = th * TILE_W + tw;
  int num_threads = TILE_H * TILE_W;               // 256

  int ih_base = oh0 * stride - padding;
  int iw_base = ow0 * stride - padding;

  int k_count = min(TK, Cout - c_out0);            // valid outputs in this group

  // ---- Loop over Cin in chunks of TC ----
  for (int c_base = 0; c_base < Cin; c_base += TC) {
    int c_count = min(TC, Cin - c_base);

    // (1) Load input tile — ONCE, shared across all TILE_K output channels
    //     Consecutive threads → consecutive iw_off → coalesced global reads
    int total_in = c_count * tile_elems;
    for (int t = lin_tid; t < total_in; t += num_threads) {
      int c_off  = t / tile_elems;
      int rem    = t % tile_elems;
      int ih_off = rem / tile_in_w;
      int iw_off = rem % tile_in_w;
      int c_in = c_base + c_off;
      int ih = ih_base + ih_off;
      int iw = iw_base + iw_off;
      float v = 0.0f;
      if ((unsigned)ih < (unsigned)Hin && (unsigned)iw < (unsigned)Win)
        v = __ldg(&input[((n * Cin + c_in) * Hin + ih) * Win + iw]);
      s_in[c_off * tile_elems + rem] = v;
    }

    // (2) Load weights — only when WSTAGE=true
    //     WSTAGE=false: skip staging, read directly from global via __ldg
    if (WSTAGE) {
      int total_w = k_count * c_count * KK;
      for (int t = lin_tid; t < total_w; t += num_threads) {
        int k_off = t / (c_count * KK);
        int rem_w = t % (c_count * KK);
        int c_off = rem_w / KK;
        int kk    = rem_w % KK;
        int c_out = c_out0 + k_off;
        int c_in  = c_base + c_off;
        s_w[(k_off * TC + c_off) * KK + kk] =
            __ldg(&weight[((c_out * Cin + c_in) * KK) + kk]);
      }
    }

    __syncthreads();

    // (3) Compute: x_val loaded once from smem, reused for TK fmaf's
    //     (A) k < k_count — branch-free inner loop
    //     (C) WSTAGE selects weight source at compile-time
    //     KSIZE compile-time → kh/kw loops fully unrolled by nvcc
    if (oh < Hout && ow < Wout) {
      int base_h = th * stride;
      int base_w = tw * stride;

      for (int c_off = 0; c_off < c_count; ++c_off) {
        const float* sin_c = s_in + c_off * tile_elems;

        #pragma unroll
        for (int kh = 0; kh < KSIZE; ++kh) {
          int row = (base_h + kh) * tile_in_w + base_w;
          #pragma unroll
          for (int kw = 0; kw < KSIZE; ++kw) {
            float x_val = sin_c[row + kw];   // 1 smem read
            // (A) loop bound = k_count, no per-k branch
            for (int k = 0; k < k_count; ++k) {
              float w_val;
              if (WSTAGE) {
                w_val = s_w[(k * TC + c_off) * KK + kh * KSIZE + kw];
              } else {
                int c_out = c_out0 + k;
                int c_in  = c_base + c_off;
                w_val = __ldg(&weight[((c_out * Cin + c_in) * KK) + kh * KSIZE + kw]);
              }
              acc[k] = fmaf(x_val, w_val, acc[k]);
            }
          }
        }
      }
    }

    __syncthreads();
  }

  // ---- Write k_count outputs (no per-k branch) ----
  if (oh < Hout && ow < Wout) {
    for (int k = 0; k < k_count; ++k) {
      int c_out = c_out0 + k;
      float val = acc[k] + __ldg(&bias[c_out]);
      if (apply_relu) val = fmaxf(val, 0.0f);
      output[((n * Cout + c_out) * Hout + oh) * Wout + ow] = val;
    }
  }
}

// Explicit template instantiations:
//   TK ∈ {4,8} × WSTAGE ∈ {T,F} × KSIZE ∈ {1,3} × TC(per KSIZE)
//   KSIZE=1: TC ∈ {4,8,16}  — pointwise, chunk 반복 최소화가 핵심
//   KSIZE=3: TC ∈ {2,4,8}   — smem_in vs occupancy 균형
#define INST(TK,WS,KS,TC) \
  template __global__ void conv_relu_forward_tiled_kernel<TK,WS,KS,TC>( \
    const float*,const float*,const float*,float*, \
    int,int,int,int,int,int,int,int,int,int);
// KSIZE=1, TC ∈ {4,8,16}, TK ∈ {4,8}
INST(4,true ,1,4)  INST(4,false,1,4)
INST(4,true ,1,8)  INST(4,false,1,8)
INST(4,true ,1,16) INST(4,false,1,16)
// TK=8: K=1 전용 — input tile 공유 극대화 (8 output channels)
INST(8,true ,1,4)  INST(8,false,1,4)
INST(8,true ,1,8)  INST(8,false,1,8)
INST(8,true ,1,16) INST(8,false,1,16)
// KSIZE=3, TC ∈ {2,4,8}, TK=4 only
INST(4,true ,3,2)  INST(4,false,3,2)
INST(4,true ,3,4)  INST(4,false,3,4)
INST(4,true ,3,8)  INST(4,false,3,8)
#undef INST

// =======================================================
// 3) BN folding kernel (kept, with minor robustness)
// =======================================================
__global__ void fold_bn_kernel(
    const float* __restrict__ conv_weight, // [Cout, Cin, Kh, Kw]
    const float* __restrict__ conv_bias,   // [Cout] or nullptr
    const float* __restrict__ bn_gamma,    // [Cout]
    const float* __restrict__ bn_beta,     // [Cout]
    const float* __restrict__ bn_mean,     // [Cout]
    const float* __restrict__ bn_var,      // [Cout]
    float* __restrict__ folded_weight,     // [Cout, Cin, Kh, Kw]
    float* __restrict__ folded_bias,       // [Cout]
    float eps,
    int Cout, int Cin, int Kh, int Kw
) {
  int c_out = blockIdx.y;
  int elem_id = blockIdx.x * blockDim.x + threadIdx.x;

  if (c_out >= Cout) return;

  int per_out = Cin * Kh * Kw;

  // compute scale once per c_out
  __shared__ float s_scale;
  if (threadIdx.x == 0) {
    float denom = rsqrtf(bn_var[c_out] + eps);
    s_scale = bn_gamma[c_out] * denom;
  }
  __syncthreads();

  if (elem_id < per_out) {
    int idx = c_out * per_out + elem_id;
    folded_weight[idx] = conv_weight[idx] * s_scale;
  }

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    float cb = conv_bias ? conv_bias[c_out] : 0.0f;
    folded_bias[c_out] = (cb - bn_mean[c_out]) * s_scale + bn_beta[c_out];
  }
}

// =======================================================
// C++ wrappers
// =======================================================
torch::Tensor conv_relu_forward_naive_cuda(
    torch::Tensor input,
    torch::Tensor folded_weight,
    torch::Tensor folded_bias,
    int64_t stride,
    int64_t padding,
    bool apply_relu
) {
  CHECK_INPUT(input);
  CHECK_INPUT(folded_weight);
  CHECK_INPUT(folded_bias);

  TORCH_CHECK(input.dim() == 4, "input must be NCHW");
  TORCH_CHECK(folded_weight.dim() == 4, "weight must be [Cout,Cin,Kh,Kw]");
  TORCH_CHECK(folded_bias.dim() == 1, "bias must be [Cout]");

  int N   = (int)input.size(0);
  int Cin = (int)input.size(1);
  int Hin = (int)input.size(2);
  int Win = (int)input.size(3);

  int Cout = (int)folded_weight.size(0);
  int K    = (int)folded_weight.size(2);

  TORCH_CHECK((int)folded_weight.size(1) == Cin, "weight Cin mismatch");
  TORCH_CHECK(folded_weight.size(2) == folded_weight.size(3), "only square kernel supported");
  TORCH_CHECK((int)folded_bias.size(0) == Cout, "bias Cout mismatch");

  int Hout = (Hin + 2 * (int)padding - K) / (int)stride + 1;
  int Wout = (Win + 2 * (int)padding - K) / (int)stride + 1;

  auto output = torch::empty({N, Cout, Hout, Wout}, input.options());

  int total = N * Cout * Hout * Wout;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;

  cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();

  conv_relu_forward_naive_kernel<<<blocks, threads, 0, stream>>>(
      input.data_ptr<float>(),
      folded_weight.data_ptr<float>(),
      folded_bias.data_ptr<float>(),
      output.data_ptr<float>(),
      N, Cin, Cout, Hin, Win, Hout, Wout,
      K, (int)stride, (int)padding,
      apply_relu ? 1 : 0
  );
  cuda_check_last_error("conv_relu_forward_naive_kernel launch failed");
  return output;
}

// Helper: dispatch to the right template instantiation
template<int TK, bool WSTAGE, int KSIZE, int TC>
static void launch_tiled_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int Cin, int Cout, int Hin, int Win, int Hout, int Wout,
    int stride, int padding, int apply_relu,
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream)
{
  conv_relu_forward_tiled_kernel<TK, WSTAGE, KSIZE, TC><<<grid, block, smem_bytes, stream>>>(
      input, weight, bias, output,
      N, Cin, Cout, Hin, Win, Hout, Wout,
      stride, padding, apply_relu);
}

torch::Tensor conv_relu_forward_tiled_cuda(
    torch::Tensor input,
    torch::Tensor folded_weight,
    torch::Tensor folded_bias,
    int64_t stride,
    int64_t padding,
    bool apply_relu,
    int64_t tile_k,          // 4 or 8 (8: K=1 only) — register pressure vs reuse
    int64_t weight_in_smem,  // -1=auto, 0=force off, 1=force on
    int64_t tile_c           // -1=auto, or explicit {2,4,8,16}
                             //   auto: K=1→16, K=3 stride≥2→2, K=3 stride=1→4
) {
  CHECK_INPUT(input);
  CHECK_INPUT(folded_weight);
  CHECK_INPUT(folded_bias);

  TORCH_CHECK(input.dim() == 4, "input must be NCHW");
  TORCH_CHECK(folded_weight.dim() == 4, "weight must be [Cout,Cin,Kh,Kw]");
  TORCH_CHECK(folded_bias.dim() == 1, "bias must be [Cout]");
  TORCH_CHECK(tile_k == 4 || tile_k == 8,
              "tile_k must be 4 or 8");

  int N   = (int)input.size(0);
  int Cin = (int)input.size(1);
  int Hin = (int)input.size(2);
  int Win = (int)input.size(3);

  int Cout = (int)folded_weight.size(0);
  int K    = (int)folded_weight.size(2);

  TORCH_CHECK((int)folded_weight.size(1) == Cin, "weight Cin mismatch");
  TORCH_CHECK(folded_weight.size(2) == folded_weight.size(3), "only square kernel supported");
  TORCH_CHECK((int)folded_bias.size(0) == Cout, "bias Cout mismatch");
  TORCH_CHECK(tile_k != 8 || K == 1, "tile_k=8 is only supported for K=1");

  int Hout = (Hin + 2 * (int)padding - K) / (int)stride + 1;
  int Wout = (Win + 2 * (int)padding - K) / (int)stride + 1;

  // Fallback to naive kernel:
  //   (1) spatial이 작아 thread 낭비
  //   (2) Cin*K*K가 작아 smem 오버헤드 > 이득
  //   (3) K ∉ {1,3}: 미지원 커널 크기
  bool spatial_too_small  = (Hout < TILE_H || Wout < TILE_W);
  bool workload_too_light = (Cin * K * K < 256);
  bool unsupported_k      = (K != 1 && K != 3);

  if (spatial_too_small || workload_too_light || unsupported_k) {
    auto output = torch::empty({N, Cout, Hout, Wout}, input.options());
    int total = N * Cout * Hout * Wout;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();
    conv_relu_forward_naive_kernel<<<blocks, threads, 0, stream>>>(
        input.data_ptr<float>(),
        folded_weight.data_ptr<float>(),
        folded_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, Cin, Cout, Hin, Win, Hout, Wout,
        K, (int)stride, (int)padding,
        apply_relu ? 1 : 0
    );
    cuda_check_last_error("conv_relu_forward_tiled_kernel (naive fallback) failed");
    return output;
  }

  // WSTAGE auto: K=3→smem, K=1→cache (but smem if stride=1 && Cin≥128)
  bool ws;
  if (weight_in_smem < 0)
    ws = (K == 3) || (K == 1 && stride == 1 && Cin >= 128);
  else
    ws = (weight_in_smem != 0);

  // TC auto: initial heuristic
  int tc;
  if (tile_c < 0) {
    if (K == 1) tc = (stride >= 2) ? 8 : 16;
    else if (stride >= 2) tc = 2;
    else tc = 4;
  } else {
    tc = (int)tile_c;
  }

  // smem-based TC correction: target 24~32 KB sweet spot
  // 초기 heuristic이 stride/resolution 조합에서 빗나갈 수 있으므로
  // 실제 smem 계산 후 valid TC 범위 내에서 보정
  if (tile_c < 0) {
    int tk_ = (int)tile_k;
    int tile_in_h_ = TILE_H * (int)stride + (K - 1);
    int tile_in_w_ = TILE_W * (int)stride + (K - 1);
    int tile_elems_ = tile_in_h_ * tile_in_w_;
    auto calc_smem = [&](int t) -> size_t {
      size_t si = (size_t)t * tile_elems_ * sizeof(float);
      size_t sw = ws ? (size_t)(tk_ * t * K * K) * sizeof(float) : 0;
      return si + sw;
    };
    const int valid_k1[] = {4, 8, 16};
    const int valid_k3[] = {2, 4, 8};
    const int* vtc = (K == 1) ? valid_k1 : valid_k3;
    size_t smem_now = calc_smem(tc);
    if (smem_now > 32u * 1024u) {
      // Too big → reduce tc
      for (int i = 2; i >= 0; --i) {
        if (vtc[i] < tc && calc_smem(vtc[i]) <= 32u * 1024u) { tc = vtc[i]; break; }
      }
    } else if (smem_now < 24u * 1024u) {
      // Room to grow → increase tc for fewer Cin chunks
      for (int i = 0; i < 3; ++i) {
        if (vtc[i] > tc && calc_smem(vtc[i]) <= 32u * 1024u) tc = vtc[i];
      }
    }
  }

  // Validate TC against available instantiations
  if (K == 1) {
    TORCH_CHECK(tc == 4 || tc == 8 || tc == 16,
                "tile_c for K=1 must be 4, 8, or 16, got ", tc);
  } else {
    TORCH_CHECK(tc == 2 || tc == 4 || tc == 8,
                "tile_c for K=3 must be 2, 4, or 8, got ", tc);
  }

  int TK = (int)tile_k;
  auto output = torch::empty({N, Cout, Hout, Wout}, input.options());

  int tiles_w = (Wout + TILE_W - 1) / TILE_W;
  int tiles_h = (Hout + TILE_H - 1) / TILE_H;

  dim3 grid(tiles_w * tiles_h, N, (Cout + TK - 1) / TK);
  dim3 block(TILE_W, TILE_H);  // 16×16 = 256 threads

  int tile_in_h = TILE_H * (int)stride + (K - 1);
  int tile_in_w = TILE_W * (int)stride + (K - 1);

  // smem: input tile [tc][tile_elems] + optional weight [TK][tc][K²]
  size_t smem_in = (size_t)tc * tile_in_h * tile_in_w * sizeof(float);
  size_t smem_w  = ws ? (size_t)(TK * tc * K * K) * sizeof(float) : 0;
  size_t smem_bytes = smem_in + smem_w;

  // Query runtime max shared memory per block (48/64/96/100 KB depending on GPU)
  int smem_limit_bytes = 48 * 1024; // safe default
  {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&smem_limit_bytes,
                           cudaDevAttrMaxSharedMemoryPerBlock, dev);
  }
  if (static_cast<int>(smem_bytes) > smem_limit_bytes) {
    auto output_fb = torch::empty({N, Cout, Hout, Wout}, input.options());
    int total = N * Cout * Hout * Wout;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    cudaStream_t stream_fb = at::cuda::getDefaultCUDAStream().stream();
    conv_relu_forward_naive_kernel<<<blocks, threads, 0, stream_fb>>>(
        input.data_ptr<float>(),
        folded_weight.data_ptr<float>(),
        folded_bias.data_ptr<float>(),
        output_fb.data_ptr<float>(),
        N, Cin, Cout, Hin, Win, Hout, Wout,
        K, (int)stride, (int)padding,
        apply_relu ? 1 : 0
    );
    cuda_check_last_error("conv_relu_forward_tiled_kernel (smem overflow fallback) failed");
    return output_fb;
  }

  cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();

  const float* in_ptr = input.data_ptr<float>();
  const float* w_ptr  = folded_weight.data_ptr<float>();
  const float* b_ptr  = folded_bias.data_ptr<float>();
  float* out_ptr      = output.data_ptr<float>();
  int relu_flag       = apply_relu ? 1 : 0;

  BF_LOG(
    "[tiled launch] ",
    "N=", N, " Cin=", Cin, " Cout=", Cout,
    " Hin=", Hin, " Win=", Win, " Hout=", Hout, " Wout=", Wout,
    " K=", K, " stride=", (int)stride, " padding=", (int)padding,
    " tile_k=", (int)tile_k, " tc=", tc, " ws=", (int)ws,
    " TILE_H=", TILE_H, " TILE_W=", TILE_W,
    " tile_in_h=", tile_in_h, " tile_in_w=", tile_in_w,
    " smem_bytes=", (long long)smem_bytes,
    " grid=(", (int)grid.x, ",", (int)grid.y, ",", (int)grid.z, ")",
    " block=(", (int)block.x, ",", (int)block.y, ",", (int)block.z, ")"
  );

  // Dispatch: TK ∈ {4,8} × WSTAGE ∈ {T,F} × KSIZE ∈ {1,3} × TC(per K)
  #define D(TK_V, WS_V, K_V, TC_V) \
    launch_tiled_kernel<TK_V, WS_V, K_V, TC_V>(in_ptr, w_ptr, b_ptr, out_ptr, \
        N, Cin, Cout, Hin, Win, Hout, Wout, (int)stride, (int)padding, \
        relu_flag, grid, block, smem_bytes, stream)

  #define DISPATCH_WS_TC_K1(TK_V) \
    if (ws) { \
      if (tc==4) D(TK_V,true,1,4); else if (tc==8) D(TK_V,true,1,8); else D(TK_V,true,1,16); \
    } else { \
      if (tc==4) D(TK_V,false,1,4); else if (tc==8) D(TK_V,false,1,8); else D(TK_V,false,1,16); \
    }

  #define DISPATCH_WS_TC_K3(TK_V) \
    if (ws) { \
      if (tc==2) D(TK_V,true,3,2); else if (tc==4) D(TK_V,true,3,4); else D(TK_V,true,3,8); \
    } else { \
      if (tc==2) D(TK_V,false,3,2); else if (tc==4) D(TK_V,false,3,4); else D(TK_V,false,3,8); \
    }

  if (K == 1) {
    if (tile_k == 8) { DISPATCH_WS_TC_K1(8); }
    else { DISPATCH_WS_TC_K1(4); }
  } else {
    DISPATCH_WS_TC_K3(4);
  }

  #undef D
  #undef DISPATCH_WS_TC_K1
  #undef DISPATCH_WS_TC_K3
  cuda_check_last_error("conv_relu_forward_tiled_kernel launch failed");
  return output;
}

std::vector<torch::Tensor> fold_bn_cuda(
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,   // can be undefined
    torch::Tensor bn_gamma,
    torch::Tensor bn_beta,
    torch::Tensor bn_mean,
    torch::Tensor bn_var,
    double eps
) {
  CHECK_INPUT(conv_weight);
  TORCH_CHECK(conv_weight.dim() == 4, "conv_weight must be [Cout,Cin,Kh,Kw]");

  CHECK_INPUT(bn_gamma);
  CHECK_INPUT(bn_beta);
  CHECK_INPUT(bn_mean);
  CHECK_INPUT(bn_var);

  int Cout = (int)conv_weight.size(0);
  int Cin  = (int)conv_weight.size(1);
  int Kh   = (int)conv_weight.size(2);
  int Kw   = (int)conv_weight.size(3);

  TORCH_CHECK(bn_gamma.numel() == Cout, "bn_gamma size mismatch");
  TORCH_CHECK(bn_beta.numel()  == Cout, "bn_beta size mismatch");
  TORCH_CHECK(bn_mean.numel()  == Cout, "bn_mean size mismatch");
  TORCH_CHECK(bn_var.numel()   == Cout, "bn_var size mismatch");

  const float* conv_bias_ptr = nullptr;
  if (conv_bias.defined()) {
    CHECK_INPUT(conv_bias);
    TORCH_CHECK(conv_bias.dim() == 1 && conv_bias.numel() == Cout, "conv_bias must be [Cout]");
    conv_bias_ptr = conv_bias.data_ptr<float>();
  }

  auto folded_weight = torch::empty_like(conv_weight);
  auto folded_bias   = torch::empty({Cout}, conv_weight.options());

  int per_out = Cin * Kh * Kw;
  int threads = 256;
  int blocks_x = (per_out + threads - 1) / threads;
  int blocks_y = Cout;

  dim3 grid(blocks_x, blocks_y);
  dim3 block(threads);

  cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();

  fold_bn_kernel<<<grid, block, 0, stream>>>(
      conv_weight.data_ptr<float>(),
      conv_bias_ptr,
      bn_gamma.data_ptr<float>(),
      bn_beta.data_ptr<float>(),
      bn_mean.data_ptr<float>(),
      bn_var.data_ptr<float>(),
      folded_weight.data_ptr<float>(),
      folded_bias.data_ptr<float>(),
      (float)eps,
      Cout, Cin, Kh, Kw
  );
  cuda_check_last_error("fold_bn_kernel launch failed");

  return {folded_weight, folded_bias};
}

// =======================================================
// 4) ATen wrappers: BN-folded conv via cuDNN (at::conv2d)
//    - folding은 CUDA 커널로 (init 시 1회), conv 연산은 cuDNN에 위임
//    - conv only: BN 제거 순수 효과 프로파일링용
//    - conv + relu: 완전한 fused 경로
// =======================================================

// Conv만 (ReLU 없음) — BN 제거 순수 효과 측정용
torch::Tensor bn_folded_conv_aten_cuda(
    torch::Tensor input,
    torch::Tensor folded_weight,
    torch::Tensor folded_bias,
    int64_t stride,
    int64_t padding
) {
  CHECK_INPUT(input);
  CHECK_INPUT(folded_weight);
  CHECK_INPUT(folded_bias);

  return at::conv2d(input, folded_weight, folded_bias,
                    /*stride=*/{stride, stride},
                    /*padding=*/{padding, padding});
}

// Conv + ReLU — BN 제거 + ReLU 커널 하나 추가
torch::Tensor bn_folded_conv_relu_aten_cuda(
    torch::Tensor input,
    torch::Tensor folded_weight,
    torch::Tensor folded_bias,
    int64_t stride,
    int64_t padding
) {
  CHECK_INPUT(input);
  CHECK_INPUT(folded_weight);
  CHECK_INPUT(folded_bias);

  auto output = at::conv2d(input, folded_weight, folded_bias,
                           /*stride=*/{stride, stride},
                           /*padding=*/{padding, padding});
  return at::relu_(output);
}

// =======================================================
// 5) CUTLASS GEMM-based 1×1 Conv + bias [+ ReLU]
//    Defined in conv1x1_cutlass.cu, declared here for pybind
// =======================================================
// --- original API (updated: +apply_tf32, +return_channels_last) ---
torch::Tensor conv1x1_cutlass_forward(
    torch::Tensor input,
    torch::Tensor folded_weight,
    torch::Tensor folded_bias,
    int64_t stride,
    bool apply_relu,
    bool apply_tf32,
    bool return_channels_last
);

// --- packed-weight API (no stride param; weight is 2-D) ---
torch::Tensor conv1x1_cutlass_forward_packed(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor bias,
    bool apply_relu,
    bool apply_tf32,
    bool return_channels_last
);

// --- weight packing utility ---
torch::Tensor conv1x1_cutlass_pack_weight(torch::Tensor weight);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // --- Hand-written CUDA conv kernels (교육용) ---
  m.def("bn_folded_conv_relu_naive", &conv_relu_forward_naive_cuda,
        "Conv(with folded BN) + optional ReLU forward (naive) (CUDA)",
        py::arg("input"), py::arg("folded_weight"), py::arg("folded_bias"),
        py::arg("stride"), py::arg("padding"), py::arg("apply_relu") = true);
  m.def("bn_folded_conv_relu_tiled", &conv_relu_forward_tiled_cuda,
        "Conv(with folded BN) + optional ReLU forward (tiled) (CUDA)\n"
        "  K=1/K=3 전용 커널 (compile-time unroll), 그 외 → naive fallback\n"
        "  tile_k:  4 or 8 (Cout grouping; 8 only for K=1)\n"
        "  weight_in_smem: -1=auto(K=1 s1&Cin≥128→smem, else cache; K=3→smem), 0=off, 1=on\n"
        "  tile_c:  -1=auto(smem 24~32KB target), or {2,4,8,16}",
        py::arg("input"), py::arg("folded_weight"), py::arg("folded_bias"),
        py::arg("stride"), py::arg("padding"), py::arg("apply_relu") = true,
        py::arg("tile_k") = 4, py::arg("weight_in_smem") = -1,
        py::arg("tile_c") = static_cast<int64_t>(-1));

  // --- ATen/cuDNN conv wrappers (공정 벤치마크용) ---
  m.def("bn_folded_conv_aten", &bn_folded_conv_aten_cuda,
        "Conv(with folded BN) via ATen/cuDNN — NO ReLU (profiling)",
        py::arg("input"), py::arg("folded_weight"), py::arg("folded_bias"),
        py::arg("stride"), py::arg("padding"));
  m.def("bn_folded_conv_relu_aten", &bn_folded_conv_relu_aten_cuda,
        "Conv(with folded BN) + ReLU via ATen/cuDNN",
        py::arg("input"), py::arg("folded_weight"), py::arg("folded_bias"),
        py::arg("stride"), py::arg("padding"));

  // --- BN folding kernel ---
  m.def("fold_bn_into_conv", &fold_bn_cuda,
        "Fold BatchNorm into Conv params (CUDA) -> (folded_weight, folded_bias)");

  // --- CUTLASS GEMM-based 1×1 Conv (K=1 stride=1 전용) ---
  m.def("conv1x1_cutlass", &conv1x1_cutlass_forward,
        "1x1 Conv via CUTLASS GEMM + bias [+ ReLU] epilogue (v2).\n"
        "  K=1, stride=1 전용. input은 channels_last contiguous 필수.\n"
        "  apply_relu:  True → epilogue에서 ReLU 퓨전.\n"
        "  apply_tf32:  True → TF32 TensorOp (SM80+), False → FP32 SIMT.\n"
        "  return_channels_last: True → output channels_last 유지, False → NCHW.",
        py::arg("input"), py::arg("folded_weight"), py::arg("folded_bias"),
        py::arg("stride") = 1, py::arg("apply_relu") = false,
        py::arg("apply_tf32") = false, py::arg("return_channels_last") = true);

  m.def("conv1x1_cutlass_packed", &conv1x1_cutlass_forward_packed,
        "1x1 Conv via CUTLASS GEMM (packed weight, no stride param).\n"
        "  packed_weight: [Cout, Cin] 2-D contiguous (conv1x1_cutlass_pack_weight로 생성).\n"
        "  input은 channels_last contiguous 필수.",
        py::arg("input"), py::arg("packed_weight"), py::arg("bias"),
        py::arg("apply_relu") = false,
        py::arg("apply_tf32") = false, py::arg("return_channels_last") = true);

  m.def("conv1x1_cutlass_pack_weight", &conv1x1_cutlass_pack_weight,
        "Pack [Cout,Cin,1,1] weight to [Cout,Cin] 2-D contiguous for conv1x1_cutlass_packed.\n"
        "  호출자에서 한 번만 실행하여 캐시할 것.",
        py::arg("weight"));
}
