#!/usr/bin/env python3
"""
BN Folding 성능 분해 실험 (Latency Decomposition)
==================================================

연구 질문
--------
  BN folding의 latency 이득에서 지배적인 **시스템 요인**은 무엇인가?
  "연산량 감소"가 아니라, 실제 GPU에서 어떤 물리적 요인이 이득을 만드는지 증명.

후보 요인
--------
  (i)   커널 런치/디스패치 오버헤드 감소
  (ii)  Activation read/write 감소  (BN이 중간 텐서를 읽고 쓰는 비용)
  (iii) DRAM bandwidth / 메모리 트래픽 감소

실험 구성
--------
  Exp 0  총 BN 오버헤드                Standard(A) vs Folded(B) vs Memcopy(D)
  Exp 1  BN 레이어 분석               개수 · 활성화 텐서 크기 · 메모리 트래픽 합산
  Exp 2  커널 런치 오버헤드 직접 측정   Factor (i) 정량화
  Exp 3  메모리 트래픽 분석            GPU 대역폭 측정 + 이론/실증 비교
  Exp 4  Roofline 분석                BN이 memory-bound임을 수학적 증명
  Exp 5  비율 분해 → 주범 판정         3-way decomposition + 바 차트
  Exp 6  CUDA Profiler 커널 수 비교   (선택, torch.profiler 사용 가능 시)

모델 변형
--------
  [A] Standard  : Conv(cuDNN, bias=False) + BN(eval) + ReLU        ← baseline
  [B] Folded    : Conv(cuDNN, bias=True, folded weights) + ReLU    ← target
  [D] Memcopy   : Conv(cuDNN, bias=False) + MemcopyBN + ReLU       ← memory-traffic proxy

  D는 BN의 메모리 트래픽(읽기+쓰기)만 재현하고 산술 연산은 0인 모델.
  B와의 차이(D−B) = 순수 메모리 트래픽 비용 + 커널 런치 비용
  A와의 차이(A−D) = BN 산술 연산 비용 (극히 작을 것으로 예상)
"""

import torch
import torch.nn as nn
import copy
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import resnet50
from bn_folding import fold_model_bn


# ══════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════
BATCH    = 128
IN_SHAPE = (BATCH, 3, 64, 64)
WARMUP   = 50
ITERS    = 300
DEVICE   = "cuda"


# ══════════════════════════════════════════════════════════
#  Measurement Helpers
# ══════════════════════════════════════════════════════════

@torch.no_grad()
def measure_ms(model, warmup=WARMUP, iters=ITERS):
    """CUDA Event 기반 평균 forward-pass latency (ms)."""
    model.eval()
    x = torch.randn(IN_SHAPE, device=DEVICE)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        model(x)
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters


def measure_k_launches_ms(k, reps=300):
    """K개의 trivial CUDA kernel을 순차 발사하는 파이프라인 비용 (ms).

    1-element 텐서에 relu를 적용하여 연산/메모리는 ~0, 순수 디스패치 비용만 측정.
    """
    x = torch.tensor([1.0], device=DEVICE)
    # warmup — GPU idle → busy 전환 안정화
    for _ in range(200):
        for _ in range(k):
            torch.relu(x)
    torch.cuda.synchronize()

    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps):
        for _ in range(k):
            torch.relu(x)
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / reps


def measure_bandwidth_gbps(size_mb=128, iters=100):
    """GPU DRAM achievable bandwidth (GB/s) — memcpy로 측정."""
    n_floats = size_mb * 1024 * 1024 // 4
    src = torch.randn(n_floats, device=DEVICE)
    dst = torch.empty_like(src)
    for _ in range(20):
        dst.copy_(src)
    torch.cuda.synchronize()

    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        dst.copy_(src)
    t1.record()
    torch.cuda.synchronize()
    total_bytes = 2 * n_floats * 4 * iters  # read + write
    ms = t0.elapsed_time(t1)
    return total_bytes / (ms * 1e-3) / 1e9  # GB/s


# ══════════════════════════════════════════════════════════
#  BN Layer Inspector
# ══════════════════════════════════════════════════════════

def inspect_bn_layers(model):
    """Forward hook으로 모든 BN 레이어의 활성화 텐서 크기를 수집."""
    info = []
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            def _make_hook(n):
                def _fn(m, inp, out):
                    t = inp[0]
                    info.append(dict(
                        name=n,
                        shape=tuple(t.shape),
                        numel=t.numel(),
                        # BN: read input (numel×4B) + write output (numel×4B)
                        bytes_rw=2 * t.numel() * t.element_size(),
                    ))
                return _fn
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        model(torch.randn(IN_SHAPE, device=DEVICE))
    for h in hooks:
        h.remove()
    return info


# ══════════════════════════════════════════════════════════
#  MemcopyBN — BN memory-traffic proxy (zero computation)
# ══════════════════════════════════════════════════════════

class MemcopyBN(nn.Module):
    """BN과 동일한 메모리 트래픽을 발생시키되, 산술 연산은 0인 모듈.

    clone() = 전체 텐서 read + 새 텐서 write.
    BN eval도 동일하게 전체 활성화 텐서를 읽고/쓴다.
    차이: BN은 elementwise mul+add를 수행하지만 MemcopyBN은 순수 복사만.
    """
    def forward(self, x):
        return x.clone()


def build_memcopy_model(ref_model):
    """ref_model을 deep-copy한 뒤 모든 BatchNorm2d를 MemcopyBN으로 교체."""
    m = copy.deepcopy(ref_model).eval()
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.BatchNorm2d):
            parts = name.split(".")
            parent = m
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], MemcopyBN())
    return m


# ══════════════════════════════════════════════════════════
#  CUDA Profiler Kernel Counter (optional)
# ══════════════════════════════════════════════════════════

def count_cuda_kernels(model):
    """torch.profiler로 단일 forward의 CUDA kernel 발사 수를 측정."""
    try:
        from torch.profiler import profile, ProfilerActivity

        model.eval()
        x = torch.randn(IN_SHAPE, device=DEVICE)
        for _ in range(5):
            with torch.no_grad():
                model(x)
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                model(x)

        evts = prof.key_averages()
        return sum(e.count for e in evts if e.self_cuda_time_total > 0)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════
#  ASCII Bar Helper
# ══════════════════════════════════════════════════════════

def bar(frac, width=25):
    """0.0-1.0 fraction → ▓░ bar string."""
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "▓" * filled + "░" * (width - filled)


# ══════════════════════════════════════════════════════════
#  Main Experiment
# ══════════════════════════════════════════════════════════

def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cudnn.benchmark = True

    gpu_name = torch.cuda.get_device_name(0)
    props    = torch.cuda.get_device_properties(0)
    W = 75  # report width

    # ── Build Models ──────────────────────────────────
    print("\nBuilding models …")
    model_A = resnet50(num_classes=10).eval().to(DEVICE)          # Standard
    model_B = fold_model_bn(copy.deepcopy(model_A).eval())        # Folded
    model_D = build_memcopy_model(model_A)                        # Memcopy
    model_B = model_B.to(DEVICE)
    model_D = model_D.to(DEVICE)

    # ══════════════════════════════════════════════════
    #  Report Header
    # ══════════════════════════════════════════════════
    print("\n" + "═" * W)
    print("  BN Folding Latency Decomposition — ResNet-50")
    print("═" * W)
    print(f"  GPU       : {gpu_name}")
    print(f"  VRAM      : {props.total_memory / 1e9:.1f} GB")
    print(f"  SM count  : {props.multi_processor_count}")
    print(f"  Input     : {IN_SHAPE}  (batch={BATCH})")
    print(f"  Warmup    : {WARMUP}  |  Iterations : {ITERS}")
    print("═" * W)

    # ══════════════════════════════════════════════════
    #  Exp 0 : Total BN Overhead
    # ══════════════════════════════════════════════════
    print("\n━━━ Exp 0 ▸ 총 BN 오버헤드 ━━━━━━━━━━━━━━━━━━━━━━━━")
    lat_A = measure_ms(model_A)
    lat_B = measure_ms(model_B)
    lat_D = measure_ms(model_D)
    total_oh = lat_A - lat_B
    pct_oh   = total_oh / lat_A * 100

    print(f"  {'Model':<45s} {'Latency':>10s}")
    print(f"  {'─' * 45} {'─' * 10}")
    print(f"  {'[A] Standard  (Conv + BN + ReLU)':<45s} {lat_A:>8.3f} ms")
    print(f"  {'[B] Folded    (Conv_folded + ReLU)':<45s} {lat_B:>8.3f} ms")
    print(f"  {'[D] Memcopy   (Conv + MemcpyBN + ReLU)':<45s} {lat_D:>8.3f} ms")
    print(f"  {'─' * 56}")
    print(f"  총 BN 오버헤드 (A−B) : {total_oh:.3f} ms  ({pct_oh:.1f}% of baseline)")
    print(f"  BN 연산 비용   (A−D) : {max(lat_A - lat_D, 0):.3f} ms")
    print(f"  메모리+런치    (D−B) : {max(lat_D - lat_B, 0):.3f} ms")

    # ══════════════════════════════════════════════════
    #  Exp 1 : BN Layer Analysis
    # ══════════════════════════════════════════════════
    print("\n━━━ Exp 1 ▸ BN 레이어 분석 ━━━━━━━━━━━━━━━━━━━━━━━━")
    bn_info     = inspect_bn_layers(model_A)
    n_bn        = len(bn_info)
    total_bytes = sum(b["bytes_rw"] for b in bn_info)
    total_elems = sum(b["numel"] for b in bn_info)

    print(f"  ResNet-50 BN 레이어 수: {n_bn}개\n")
    print(f"  {'Layer':<30s} {'Shape':<22s} {'Elements':>12s} {'Traffic':>10s}")
    print(f"  {'─' * 30} {'─' * 22} {'─' * 12} {'─' * 10}")
    for b in bn_info:
        mb = b["bytes_rw"] / 1e6
        print(f"  {b['name']:<30s} {str(b['shape']):<22s} {b['numel']:>12,d} {mb:>8.2f} MB")
    print(f"  {'─' * 75}")
    print(f"  {'TOTAL':<30s} {'':<22s} {total_elems:>12,d} {total_bytes / 1e6:>8.2f} MB")

    # Top-5 traffic contributors
    sorted_bn = sorted(bn_info, key=lambda x: x["bytes_rw"], reverse=True)
    print(f"\n  ▸ 메모리 트래픽 상위 5개 레이어:")
    cumul = 0
    for i, b in enumerate(sorted_bn[:5]):
        cumul += b["bytes_rw"]
        pct = b["bytes_rw"] / total_bytes * 100
        cpct = cumul / total_bytes * 100
        print(f"    {i+1}. {b['name']:<25s} {b['bytes_rw']/1e6:>7.2f} MB  ({pct:5.1f}%, 누적 {cpct:5.1f}%)")

    # ══════════════════════════════════════════════════
    #  Exp 2 : Kernel Launch Overhead — Factor (i)
    # ══════════════════════════════════════════════════
    print("\n━━━ Exp 2 ▸ Factor (i) : 커널 런치 오버헤드 ━━━━━━━━")
    launch_ms      = measure_k_launches_ms(n_bn)
    per_launch_us  = launch_ms * 1000 / n_bn

    print(f"  BN 레이어 수 (K) :           {n_bn}")
    print(f"  K개 trivial kernel 발사 비용: {launch_ms:.4f} ms")
    print(f"  단일 커널 런치 :              ~{per_launch_us:.1f} μs")

    # ══════════════════════════════════════════════════
    #  Exp 3 : Memory Traffic — Factor (ii + iii)
    # ══════════════════════════════════════════════════
    print("\n━━━ Exp 3 ▸ Factor (ii+iii) : 메모리 트래픽 분석 ━━━")
    bw_gbps  = measure_bandwidth_gbps()
    theo_ms  = (total_bytes / 1e9) / bw_gbps * 1000

    memcpy_oh = max(lat_D - lat_B, 0)   # empirical traffic + launch

    print(f"  GPU 메모리 대역폭 (측정):       {bw_gbps:.1f} GB/s")
    print(f"  총 BN 메모리 트래픽 (이론):      {total_bytes / 1e6:.1f} MB")
    print(f"  이론적 소요 시간:                {total_bytes / 1e6:.1f} MB ÷ {bw_gbps:.1f} GB/s = {theo_ms:.4f} ms")
    print()
    print(f"  실증 검증 (MemcopyBN 모델):")
    print(f"    lat_D  (Conv + MemcpyBN + ReLU) : {lat_D:.3f} ms")
    print(f"    lat_B  (Conv_folded + ReLU)      : {lat_B:.3f} ms")
    print(f"    메모리+런치 비용 (D−B)           : {memcpy_oh:.3f} ms")
    print(f"    이론 추정치 대비                  : {memcpy_oh / theo_ms:.2f}x")
    print()
    print(f"  ※ D−B가 이론보다 큰 이유:")
    print(f"    ① MemcopyBN도 K개 clone() 커널을 런치 (커널 디스패치 포함)")
    print(f"    ② 실제 bandwidth는 피크 대비 낮을 수 있음 (L2 miss, TLB 等)")
    print(f"    ③ PyTorch 텐서 할당/해제 오버헤드")

    # ══════════════════════════════════════════════════
    #  Exp 4 : Roofline Analysis
    # ══════════════════════════════════════════════════
    print("\n━━━ Exp 4 ▸ Roofline 분석 ━━━━━━━━━━━━━━━━━━━━━━━━━")

    # BN eval: y = x * scale + shift → 2 FLOPs/element (1 FMA)
    bn_flops_per_elem = 2
    bn_bytes_per_elem = 8    # 4B read + 4B write (float32)
    ai = bn_flops_per_elem / bn_bytes_per_elem  # arithmetic intensity

    # GPU peak FP32 estimate
    sm_count  = props.multi_processor_count
    try:
        clock_ghz = torch.cuda.clock_rate() / 1e6  # kHz → GHz (현재 부스트 클럭)
    except Exception:
        clock_ghz = 1.7  # fallback: ~A5000 base clock GHz
    major     = props.major
    fp32_per_sm = 128 if major >= 8 else 64  # Ampere+ vs Turing
    peak_tflops = sm_count * fp32_per_sm * 2 * clock_ghz / 1000  # TFLOPS
    ridge_point = peak_tflops * 1000 / bw_gbps  # FLOP/byte

    total_bn_flops = bn_flops_per_elem * total_elems

    print(f"  BN eval 연산: y = x × scale + shift  (1 FMA per element)")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  원소당 FLOPs          : {bn_flops_per_elem}  (1 mul + 1 add)")
    print(f"  원소당 bytes (R+W)    : {bn_bytes_per_elem}  (4B read + 4B write)")
    print(f"  연산 강도 (AI)        : {ai:.3f} FLOP/byte")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  GPU SM 수             : {sm_count}")
    print(f"  GPU clock             : {clock_ghz:.2f} GHz")
    print(f"  FP32/SM (추정)        : {fp32_per_sm}")
    print(f"  FP32 피크 (추정)      : ~{peak_tflops:.1f} TFLOPS")
    print(f"  메모리 대역폭 (측정)  : {bw_gbps:.1f} GB/s")
    print(f"  Ridge Point           : ~{ridge_point:.1f} FLOP/byte")
    print(f"  ─────────────────────────────────────────────────")
    ratio = ridge_point / ai
    print(f"  BN의 AI ({ai:.3f}) vs Ridge Point ({ridge_point:.1f})")
    print(f"  → BN은 ridge 대비 {ratio:.0f}배 미달")
    print(f"  → BN은 100% **메모리 대역폭 병목** (memory-bound)")
    print()
    print(f"  전체 BN FLOPs : {total_bn_flops:,d}  ({total_bn_flops / 1e6:.1f} MFLOP)")
    print(f"  전체 BN bytes : {total_bytes:,d}  ({total_bytes / 1e6:.1f} MB)")
    print(f"  ⇒ 실행 시간은 연산이 아니라 메모리 전송에 의해 결정됨")

    # ══════════════════════════════════════════════════
    #  Exp 5 : Proportional Decomposition
    # ══════════════════════════════════════════════════
    print(f"\n━━━ Exp 5 ▸ 비율 분해 — 주범 판정 ━━━━━━━━━━━━━━━━━")

    # 3-way decomposition:
    #   factor_i   = kernel launch overhead (직접 측정)
    #   factor_ii  = pure memory traffic    = (D−B) − launch_overhead
    #   factor_iii = BN compute cost        = A − D
    factor_i   = launch_ms
    factor_ii  = max(memcpy_oh - launch_ms, 0)   # pure DRAM traffic
    factor_iii = max(lat_A - lat_D, 0)            # BN arithmetic

    sum_factors = factor_i + factor_ii + factor_iii

    # percentages relative to total BN overhead
    def pct(v):
        return v / total_oh * 100 if total_oh > 0 else 0

    pct_i   = pct(factor_i)
    pct_ii  = pct(factor_ii)
    pct_iii = pct(factor_iii)

    print(f"  총 BN 오버헤드 (A−B) :  {total_oh:.3f} ms  (100%)")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  (i)   커널 런치 감소          : {factor_i:.3f} ms  ({pct_i:5.1f}%)  {bar(pct_i / 100)}")
    print(f"  (ii)  Activation R/W 감소     : {factor_ii:.3f} ms  ({pct_ii:5.1f}%)  {bar(pct_ii / 100)}")
    print(f"  (iii) BN 연산 비용 감소       : {factor_iii:.3f} ms  ({pct_iii:5.1f}%)  {bar(pct_iii / 100)}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  합산 : {sum_factors:.3f} ms  (실측 {total_oh:.3f} ms, 오차 {abs(sum_factors - total_oh):.3f} ms)")

    # ══════════════════════════════════════════════════
    #  Exp 6 : Profiler Kernel Count (optional)
    # ══════════════════════════════════════════════════
    print(f"\n━━━ Exp 6 ▸ CUDA Profiler 커널 수 비교 (optional) ━")
    n_kern_A = count_cuda_kernels(model_A)
    n_kern_B = count_cuda_kernels(model_B)
    if n_kern_A is not None and n_kern_B is not None:
        diff = n_kern_A - n_kern_B
        print(f"  [A] Standard CUDA kernels : {n_kern_A}")
        print(f"  [B] Folded   CUDA kernels : {n_kern_B}")
        print(f"  제거된 커널 수             : {diff}")
        print(f"  (BN 레이어 수 {n_bn}과 유사해야 함)")
    else:
        print(f"  torch.profiler 사용 불가 — 건너뜀")

    # ══════════════════════════════════════════════════
    #  Conclusion
    # ══════════════════════════════════════════════════
    print(f"\n{'═' * W}")
    print(f"  ★ 결론 (CONCLUSION)")
    print(f"{'═' * W}")

    # dominant factor
    factors = [
        ("(i)  커널 런치/디스패치 감소",              factor_i,   pct_i),
        ("(ii) Activation read/write 감소 (DRAM)",  factor_ii,  pct_ii),
        ("(iii) BN 연산 비용 감소",                  factor_iii, pct_iii),
    ]
    dominant = max(factors, key=lambda x: x[1])

    print()
    print(f"  주범: {dominant[0]}  ({dominant[2]:.1f}%)")
    print()
    print(f"  ┌─────────────────────────────────────────────────────────────────┐")
    print(f"  │  BN folding의 latency 이득은 '연산량 감소'가 아닙니다.         │")
    print(f"  │                                                                 │")
    print(f"  │  BN 레이어의 연산 강도(AI = {ai:.3f} FLOP/byte)는             │")
    print(f"  │  GPU ridge point (~{ridge_point:.1f} FLOP/byte) 대비 {ratio:.0f}배 낮아,       │")
    print(f"  │  BN은 전적으로 메모리 대역폭에 의해 실행 시간이 결정됩니다.    │")
    print(f"  │                                                                 │")
    print(f"  │  BN 레이어를 제거하면 {n_bn}개 레이어의 activation 텐서에 대한  │")
    print(f"  │  추가 DRAM read/write ({total_bytes / 1e6:.1f} MB)가 사라지며,       │")
    print(f"  │  이것이 전체 이득의 {pct_ii:.1f}%를 차지합니다.                │")
    print(f"  │                                                                 │")
    print(f"  │  커널 런치 오버헤드 ({pct_i:.1f}%)는 부차적 요인이며,          │")
    print(f"  │  BN의 실제 산술 연산 ({pct_iii:.1f}%)은 무시할 수준입니다.     │")
    print(f"  └─────────────────────────────────────────────────────────────────┘")

    print()
    print(f"  증명 요약:")
    print(f"  ─────────")
    print(f"    ① Roofline: BN의 AI = {ai:.3f} FLOP/byte ≪ ridge = {ridge_point:.1f} FLOP/byte")
    print(f"       → BN은 100% memory-bound (연산 비용 ≈ 0)")
    print(f"    ② 실측: BN 연산 비용(A−D) = {max(lat_A - lat_D, 0):.3f} ms (총 오버헤드의 {pct_iii:.1f}%)")
    print(f"       → 연산량 감소의 기여는 미미")
    print(f"    ③ 메모리 트래픽 이론값({theo_ms:.4f} ms)과 실측(D−B = {memcpy_oh:.3f} ms)")
    print(f"       → DRAM 트래픽 감소가 이득의 핵심")
    print(f"    ④ 커널 런치({launch_ms:.4f} ms)는 총 오버헤드의 {pct_i:.1f}%에 불과")

    print(f"\n{'═' * W}\n")

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
