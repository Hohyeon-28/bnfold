// file: conv1x1_cutlass.cu  (v2 — optimized)
//
// ====================================================================
// CUTLASS GEMM-based 1×1 Conv with fused bias + optional ReLU epilogue
//
// GEMM 매핑 (1×1 Conv, stride=1 전용):
//   Input  [N,Cin,H,W] channels_last  → A [M, K]  RowMajor  (M=N*H*W, K=Cin, ld=Cin)
//   Weight [Cout, Cin]  contiguous     → B [K, N]  ColMajor  (ld=Cin)
//   Bias   [Cout]       contiguous     → broadcast via C ptr, ld_C=0
//   Output [N,Cout,H,W] channels_last  → D [M, N]  RowMajor  (ld=Cout)
//
// -------- 연산 경로 (apply_tf32 플래그) --------
//   (A) FP32 SIMT (apply_tf32=false)
//       OpClassSimt + Instruction{1,1,1}
//       정확도 기준선. SM>=75 어디서든 동작.
//
//   (B) FP32 I/O + TF32 TensorOp (apply_tf32=true)
//       OpClassTensorOp + Instruction{16,8,8}
//       I/O, 가중치, 출력은 FP32. 내부 MMA가 TF32 정밀도를 사용.
//       SM80+(Ampere) 필요.
//
// -------- Bias broadcast (ld_C=0 기법) --------
//   CUTLASS epilogue에서 C 텐서 포인터를 bias 1-D 벡터에 연결하고
//   leading dimension을 0으로 설정하면, 모든 출력 행이 동일한 bias 벡터를 읽음.
//
//     RowMajor C[m][n] = ptr[m * ld + n]   (ld=0 일 때)
//                      = ptr[n]
//                      = bias[n]        ∀m
//
//   NoBetaScaling epilogue → D = alpha·Acc + C_loaded = 1.0·(A·B) + bias
//
//   안전 조건 (코드에서 TORCH_CHECK로 강제):
//     1) bias는 CUDA-allocated float32 1-D contiguous  (≥256B aligned 보장)
//     2) bias.size(0) == Cout
//     3) CUTLASS tile iterator의 predication이 Cout % vectorWidth != 0 경계를 처리
//
// -------- Tile heuristic --------
//   N_gemm(=Cout) >= 128 → Large tile 우선, 실패 시 Small fallback
//   N_gemm(=Cout) <  128 → Small tile 우선, 실패 시 Large fallback
//
//   SIMT:  Large TB{128,128, 8} Warp{32,64,8}  /  Small TB{128,64, 8} Warp{32,64,8}  kEpiVec=1
//   TF32:  Large TB{128,128,32} Warp{64,64,32} /  Small TB{128,64,32} Warp{64,32,32} kEpiVec=4
//
// -------- channels_last 정책 --------
//   C++에서는 layout 변환을 수행하지 않음 — caller(Python)이 미리 변환해야 함.
//   return_channels_last=true  → output을 channels_last stride 그대로 반환 (기본·권장)
//   return_channels_last=false → output.contiguous() (NCHW dense) 변환 후 반환
// ====================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/epilogue/thread/linear_combination.h"

// ============================================================
// Validation macros
// ============================================================
#define CHECK_CUDA(x)   TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_FLOAT(x)  TORCH_CHECK((x).scalar_type() == at::ScalarType::Float, \
                                     #x " must be float32")

#define CHECK_CHANNELS_LAST(x)                                                 \
  TORCH_CHECK((x).is_contiguous(at::MemoryFormat::ChannelsLast),               \
              #x " must be channels_last contiguous (NHWC physical layout). "   \
              "Call x = x.to(memory_format=torch.channels_last) in Python.")

#define CHECK_1D_CONTIG(x)                                                     \
  TORCH_CHECK((x).dim() == 1 && (x).is_contiguous(),                          \
              #x " must be 1-D contiguous")

#define CHECK_2D_CONTIG(x)                                                     \
  TORCH_CHECK((x).dim() == 2 && (x).is_contiguous(),                          \
              #x " must be 2-D contiguous [Cout, Cin]")

// 16-byte (128-bit) alignment check for vectorized epilogue access
#define CHECK_ALIGNED16(ptr, name)                                             \
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 16 == 0,                     \
              name " pointer must be 16-byte aligned (got 0x",                 \
              reinterpret_cast<const void*>(ptr), ")")

// ============================================================
// Runtime SM80+ guard for TF32 TensorOp path
// ============================================================
static inline void check_tf32_capability() {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  TORCH_CHECK(prop.major >= 8,
              "TF32 TensorOp requires SM80+ (Ampere or newer). "
              "Current device: sm_", prop.major, prop.minor,
              " (", prop.name, ")");
}

// ============================================================
// Element types — FP32 throughout (실험 통일성)
// ============================================================
using ElementInput    = float;
using ElementOutput   = float;
using ElementAccum    = float;
using ElementEpilogue = float;

// ============================================================
// Epilogue functors
// ============================================================
//
// NoBetaScaling → D = alpha * Accumulator + C_loaded
//   alpha = 1.0, C_loaded = bias (ld_C=0 broadcast)
//   ⇒ D = A·B + bias              (EpilogueBias)
//   ⇒ D = max(0, A·B + bias)      (EpilogueReLU)
//
// CUTLASS constraint:
//   - SIMT kernels: static_assert(kCount == 1) in DefaultGemm → scalar epilogue only
//   - TensorOp kernels: kCount=4 allowed → 128-bit vectorized store (float4)
//

// ---- TensorOp epilogue (kCount=4, 128-bit vectorized) ----
constexpr int kEpiVecTensorOp = 128 / cutlass::sizeof_bits<ElementOutput>::value;  // 4

using EpilogueReLU = cutlass::epilogue::thread::LinearCombinationRelu<
    ElementOutput, kEpiVecTensorOp, ElementAccum, ElementEpilogue,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

using EpilogueBias = cutlass::epilogue::thread::LinearCombination<
    ElementOutput, kEpiVecTensorOp, ElementAccum, ElementEpilogue,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

// ---- SIMT epilogue (kCount=1, scalar — CUTLASS DefaultGemm enforces this) ----
constexpr int kEpiVecSimt = 1;

using EpilogueReLU_Simt = cutlass::epilogue::thread::LinearCombinationRelu<
    ElementOutput, kEpiVecSimt, ElementAccum, ElementEpilogue,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

using EpilogueBias_Simt = cutlass::epilogue::thread::LinearCombination<
    ElementOutput, kEpiVecSimt, ElementAccum, ElementEpilogue,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

// ============================================================
// Architecture / swizzle
// ============================================================
using SmArch  = cutlass::arch::Sm80;    // SM86(A5000)도 Sm80 코드 호환
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// ============================================================
// GEMM type definitions — 8 variants
//   {SIMT, TF32} × {ReLU, Bias} × {Large, Small}
//
// Layout 고정: A=RowMajor, B=ColumnMajor, C/D=RowMajor
//
// SIMT:  kEpiVec=1 (scalar, CUTLASS 강제), AlignmentA/B=1 (default)
// TF32:  kEpiVec=4 (float4 vectorized), AlignmentA/B=4 (explicit)
// ============================================================

// ---- (A) FP32 SIMT path ----
// Instruction {1,1,1}, OpClassSimt, 2 stages, kEpiVec=1
// Large: TB{128,128,8}, Warp{32,64,8}
using GemmSimtReLU_L = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassSimt, SmArch,
    cutlass::gemm::GemmShape<128, 128, 8>,
    cutlass::gemm::GemmShape<32,   64, 8>,
    cutlass::gemm::GemmShape< 1,    1, 1>,
    EpilogueReLU_Simt, Swizzle, 2>;

using GemmSimtBias_L = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassSimt, SmArch,
    cutlass::gemm::GemmShape<128, 128, 8>,
    cutlass::gemm::GemmShape<32,   64, 8>,
    cutlass::gemm::GemmShape< 1,    1, 1>,
    EpilogueBias_Simt, Swizzle, 2>;

// Small: TB{128,64,8}, Warp{32,64,8}
using GemmSimtReLU_S = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassSimt, SmArch,
    cutlass::gemm::GemmShape<128, 64, 8>,
    cutlass::gemm::GemmShape<32,  64, 8>,
    cutlass::gemm::GemmShape< 1,   1, 1>,
    EpilogueReLU_Simt, Swizzle, 2>;

using GemmSimtBias_S = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassSimt, SmArch,
    cutlass::gemm::GemmShape<128, 64, 8>,
    cutlass::gemm::GemmShape<32,  64, 8>,
    cutlass::gemm::GemmShape< 1,   1, 1>,
    EpilogueBias_Simt, Swizzle, 2>;

// ---- (B) FP32 I/O + TF32 TensorOp path (SM80+ Ampere) ----
// Instruction {16,8,8}, OpClassTensorOp, 3 stages, kEpiVec=4
// AlignmentA=4, AlignmentB=4 (128-bit vectorized load, matches default)
// Large: TB{128,128,32}, Warp{64,64,32}
using GemmTF32ReLU_L = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, SmArch,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64,   64, 32>,
    cutlass::gemm::GemmShape<16,    8,  8>,
    EpilogueReLU, Swizzle, 3, /*AlignmentA=*/4, /*AlignmentB=*/4>;

using GemmTF32Bias_L = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, SmArch,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64,   64, 32>,
    cutlass::gemm::GemmShape<16,    8,  8>,
    EpilogueBias, Swizzle, 3, /*AlignmentA=*/4, /*AlignmentB=*/4>;

// Small: TB{128,64,32}, Warp{64,32,32}
using GemmTF32ReLU_S = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, SmArch,
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64,  32, 32>,
    cutlass::gemm::GemmShape<16,   8,  8>,
    EpilogueReLU, Swizzle, 3, /*AlignmentA=*/4, /*AlignmentB=*/4>;

using GemmTF32Bias_S = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, SmArch,
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64,  32, 32>,
    cutlass::gemm::GemmShape<16,   8,  8>,
    EpilogueBias, Swizzle, 3, /*AlignmentA=*/4, /*AlignmentB=*/4>;

// ============================================================
// Template helpers: GEMM 실행 + tile fallback
// ============================================================

// ============================================================
// Thread-local workspace cache (avoids torch::empty per GEMM call)
// ============================================================
static thread_local torch::Tensor g_workspace_cache;
static thread_local size_t        g_workspace_capacity = 0;

static void* get_workspace(size_t bytes, c10::Device device) {
  if (bytes == 0) return nullptr;
  if (bytes > g_workspace_capacity) {
    g_workspace_cache = torch::empty(
        {static_cast<int64_t>(bytes)},
        torch::TensorOptions().dtype(torch::kUInt8).device(device));
    g_workspace_capacity = bytes;
  }
  return g_workspace_cache.data_ptr();
}

/// 단일 GEMM type 실행. can_implement / initialize / run 시퀀스.
/// 실패 시 cutlass::Status 반환 (caller가 fallback 판단).
template <typename GemmOp>
static cutlass::Status run_gemm(
    int M, int N, int K,
    const float* A, int ld_A,
    const float* B, int ld_B,
    const float* bias,             // ld_C = 0 (broadcast)
    float* D, int ld_D,
    cudaStream_t stream,
    c10::Device device)
{
  typename GemmOp::Arguments args{
    {M, N, K},                      // problem size (M, N, K)
    {A, ld_A},                      // TensorRef A  (RowMajor)
    {B, ld_B},                      // TensorRef B  (ColMajor)
    {bias, /*ld=*/0},               // TensorRef C  — bias broadcast
    {D, ld_D},                      // TensorRef D  (RowMajor)
    {ElementEpilogue(1.0f)},        // epilogue: alpha=1.0 (NoBetaScaling → no beta)
    1                               // split-K slices
  };

  GemmOp gemm_op;
  cutlass::Status s = gemm_op.can_implement(args);
  if (s != cutlass::Status::kSuccess) return s;

  size_t ws = GemmOp::get_workspace_size(args);
  void* ws_ptr = get_workspace(ws, device);

  s = gemm_op.initialize(args, ws_ptr, stream);
  if (s != cutlass::Status::kSuccess) return s;

  return gemm_op(stream);
}

/// Primary tile 시도 → 실패 시 Fallback tile 시도
template <typename Primary, typename Fallback>
static cutlass::Status run_gemm_with_fallback(
    int M, int N, int K,
    const float* A, int ld_A,
    const float* B, int ld_B,
    const float* bias,
    float* D, int ld_D,
    cudaStream_t stream,
    c10::Device device)
{
  cutlass::Status s = run_gemm<Primary>(M, N, K, A, ld_A, B, ld_B,
                                        bias, D, ld_D, stream, device);
  if (s == cutlass::Status::kSuccess) return s;
  return run_gemm<Fallback>(M, N, K, A, ld_A, B, ld_B,
                            bias, D, ld_D, stream, device);
}

// ============================================================
// 4-way dispatch: {tf32,simt} × {relu,bias} with tile fallback
// ============================================================
static void dispatch_cutlass_gemm(
    int M, int N_gemm, int K_gemm,
    const float* A_ptr,
    const float* B_ptr,
    const float* bias_ptr,
    float* D_ptr,
    bool apply_relu,
    bool apply_tf32,
    cudaStream_t stream,
    c10::Device device)
{
  const int ld_A = K_gemm;     // RowMajor  A[M, K]
  const int ld_B = K_gemm;     // ColMajor  B[K, N]  → ld = K
  const int ld_D = N_gemm;     // RowMajor  D[M, N]

  // Tile heuristic: Cout >= 128 → large tile 우선
  const bool prefer_large = (N_gemm >= 128);

  cutlass::Status status;

  if (apply_tf32) {
    if (apply_relu) {
      status = prefer_large
        ? run_gemm_with_fallback<GemmTF32ReLU_L, GemmTF32ReLU_S>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device)
        : run_gemm_with_fallback<GemmTF32ReLU_S, GemmTF32ReLU_L>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device);
    } else {
      status = prefer_large
        ? run_gemm_with_fallback<GemmTF32Bias_L, GemmTF32Bias_S>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device)
        : run_gemm_with_fallback<GemmTF32Bias_S, GemmTF32Bias_L>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device);
    }
  } else {
    if (apply_relu) {
      status = prefer_large
        ? run_gemm_with_fallback<GemmSimtReLU_L, GemmSimtReLU_S>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device)
        : run_gemm_with_fallback<GemmSimtReLU_S, GemmSimtReLU_L>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device);
    } else {
      status = prefer_large
        ? run_gemm_with_fallback<GemmSimtBias_L, GemmSimtBias_S>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device)
        : run_gemm_with_fallback<GemmSimtBias_S, GemmSimtBias_L>(
              M, N_gemm, K_gemm, A_ptr, ld_A, B_ptr, ld_B,
              bias_ptr, D_ptr, ld_D, stream, device);
    }
  }

  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS 1x1 conv GEMM failed [M=", M, ", N=", N_gemm,
              ", K=", K_gemm, ", tf32=", apply_tf32,
              ", relu=", apply_relu, "]: ",
              cutlassGetStatusString(status));
}

// ============================================================
// Public API 1: conv1x1_cutlass_forward
//   입력: channels_last 4-D, weight [Cout,Cin,1,1] contiguous
//   내부에서 weight를 2-D view로 변환 (데이터 복사 없음)
// ============================================================
torch::Tensor conv1x1_cutlass_forward(
    torch::Tensor input,            // [N, Cin, H, W] channels_last
    torch::Tensor folded_weight,    // [Cout, Cin, 1, 1] contiguous
    torch::Tensor folded_bias,      // [Cout]
    int64_t stride,
    bool apply_relu,
    bool apply_tf32,
    bool return_channels_last
) {
  // --- validation ---
  CHECK_CUDA(input);  CHECK_FLOAT(input);
  CHECK_CHANNELS_LAST(input);

  CHECK_CUDA(folded_weight); CHECK_FLOAT(folded_weight);
  TORCH_CHECK(folded_weight.is_contiguous(), "folded_weight must be contiguous");

  CHECK_CUDA(folded_bias); CHECK_FLOAT(folded_bias);
  CHECK_1D_CONTIG(folded_bias);

  TORCH_CHECK(input.dim() == 4, "input must be 4-D [N,Cin,H,W]");
  TORCH_CHECK(folded_weight.dim() == 4
              && folded_weight.size(2) == 1 && folded_weight.size(3) == 1,
              "weight must be [Cout,Cin,1,1]");
  TORCH_CHECK(stride == 1,
              "CUTLASS 1x1 conv only supports stride=1");

  // TF32 path: runtime SM80+ guard
  if (apply_tf32) check_tf32_capability();

  const int N    = static_cast<int>(input.size(0));
  const int Cin  = static_cast<int>(input.size(1));
  const int H    = static_cast<int>(input.size(2));
  const int W    = static_cast<int>(input.size(3));
  const int Cout = static_cast<int>(folded_weight.size(0));

  TORCH_CHECK(folded_weight.size(1) == Cin, "weight Cin mismatch");
  TORCH_CHECK(folded_bias.size(0) == Cout,  "bias size != Cout");

  // Weight: [Cout,Cin,1,1] contiguous → view [Cout,Cin] (no copy)
  auto weight_2d = folded_weight.view({Cout, Cin});

  // GEMM dimensions
  const int M      = N * H * W;
  const int K_gemm = Cin;
  const int N_gemm = Cout;

  // Output: channels_last allocation
  auto output = torch::empty(
      {N, Cout, H, W},
      input.options().memory_format(at::MemoryFormat::ChannelsLast));

  // Pointers
  const float* A_ptr    = input.data_ptr<float>();
  const float* B_ptr    = weight_2d.data_ptr<float>();
  const float* bias_ptr = folded_bias.data_ptr<float>();
  float*       D_ptr    = output.data_ptr<float>();

  // ld_C=0 bias broadcast safety: 16-byte alignment for vectorized epilogue
  CHECK_ALIGNED16(A_ptr,    "input");
  CHECK_ALIGNED16(B_ptr,    "weight");
  CHECK_ALIGNED16(bias_ptr, "bias");
  CHECK_ALIGNED16(D_ptr,    "output");

  cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();

  dispatch_cutlass_gemm(M, N_gemm, K_gemm,
                        A_ptr, B_ptr, bias_ptr, D_ptr,
                        apply_relu, apply_tf32,
                        stream, input.device());

  return return_channels_last ? output : output.contiguous();
}

// ============================================================
// Public API 2: conv1x1_cutlass_forward_packed
//   packed_weight: [Cout, Cin] 2-D contiguous (Python에서 미리 변환)
//   view/contiguous 오버헤드 완전 제거
// ============================================================
torch::Tensor conv1x1_cutlass_forward_packed(
    torch::Tensor input,            // [N, Cin, H, W] channels_last
    torch::Tensor packed_weight,    // [Cout, Cin] 2-D contiguous
    torch::Tensor bias,             // [Cout]
    bool apply_relu,
    bool apply_tf32,
    bool return_channels_last
) {
  CHECK_CUDA(input);  CHECK_FLOAT(input);
  CHECK_CHANNELS_LAST(input);

  CHECK_CUDA(packed_weight); CHECK_FLOAT(packed_weight);
  CHECK_2D_CONTIG(packed_weight);

  CHECK_CUDA(bias); CHECK_FLOAT(bias);
  CHECK_1D_CONTIG(bias);

  TORCH_CHECK(input.dim() == 4, "input must be 4-D [N,Cin,H,W]");

  // TF32 path: runtime SM80+ guard
  if (apply_tf32) check_tf32_capability();

  const int N    = static_cast<int>(input.size(0));
  const int Cin  = static_cast<int>(input.size(1));
  const int H    = static_cast<int>(input.size(2));
  const int W    = static_cast<int>(input.size(3));
  const int Cout = static_cast<int>(packed_weight.size(0));

  TORCH_CHECK(packed_weight.size(1) == Cin,
              "packed_weight [Cout,Cin] Cin mismatch with input");
  TORCH_CHECK(bias.size(0) == Cout, "bias size != Cout");

  const int M      = N * H * W;
  const int K_gemm = Cin;
  const int N_gemm = Cout;

  auto output = torch::empty(
      {N, Cout, H, W},
      input.options().memory_format(at::MemoryFormat::ChannelsLast));

  const float* A_ptr    = input.data_ptr<float>();
  const float* B_ptr    = packed_weight.data_ptr<float>();
  const float* bias_ptr = bias.data_ptr<float>();
  float*       D_ptr    = output.data_ptr<float>();

  // ld_C=0 bias broadcast safety: 16-byte alignment for vectorized epilogue
  CHECK_ALIGNED16(A_ptr,    "input");
  CHECK_ALIGNED16(B_ptr,    "packed_weight");
  CHECK_ALIGNED16(bias_ptr, "bias");
  CHECK_ALIGNED16(D_ptr,    "output");

  cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();

  dispatch_cutlass_gemm(M, N_gemm, K_gemm,
                        A_ptr, B_ptr, bias_ptr, D_ptr,
                        apply_relu, apply_tf32,
                        stream, input.device());

  return return_channels_last ? output : output.contiguous();
}

// ============================================================
// Utility: weight packing
//   [Cout, Cin, 1, 1] → [Cout, Cin] contiguous
//   Python에서 한 번만 호출하여 캐시할 것.
// ============================================================
torch::Tensor conv1x1_cutlass_pack_weight(torch::Tensor weight) {
  CHECK_CUDA(weight); CHECK_FLOAT(weight);
  TORCH_CHECK(weight.dim() == 4
              && weight.size(2) == 1 && weight.size(3) == 1,
              "weight must be [Cout,Cin,1,1]");
  return weight.reshape({weight.size(0), weight.size(1)}).contiguous();
}
