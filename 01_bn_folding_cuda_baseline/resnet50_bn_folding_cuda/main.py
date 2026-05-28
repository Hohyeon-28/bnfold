"""
ResNet-50 Inference Speed Comparison: Standard vs BN Folding

공정 비교 원칙:
  - Conv 백엔드를 동일(cuDNN)하게 유지한 상태에서 BN 제거 효과만 측정
  - hand-written CUDA conv는 "교육용" 별도 섹션

비교 구조:
  [A] Standard              : Conv(cuDNN) + BN + ReLU           ← baseline
  [B] BN Fold - PyTorch     : Conv(cuDNN, folded) + ReLU        ← Python fold
  [C] BN Fold - ATen/cuDNN  : Conv(cuDNN, folded) + ReLU        ← C++ ext fold (=B와 동등, ext 검증용)
  [D] CUDA Naive kernel     : hand-written conv (folded)        ← 교육용
  [E] CUDA Tiled kernel     : hand-written conv + smem (folded) ← 교육용

핵심: A vs B,C → 동일 cuDNN conv에서 BN 레이어만 빠짐 → 순수 BN overhead 측정
"""

import torch
import torch.nn as nn

import time

from model import resnet50
from bn_folding import (
    fold_model_bn,
    fold_model_bn_cuda_naive,
    fold_model_bn_cuda_tiled,
    fold_model_bn_cuda_aten,
)


def measure_fold_time_ms(fold_fn, model_fn, warmup=3, iters=10):
    """BN folding 자체에 걸리는 시간 측정 (ms).

    fold_fn: model을 받아 folding된 model을 반환하는 함수
    model_fn: 매 iter마다 새 모델을 생성하는 callable (fold는 in-place이므로)
    """
    # Warmup
    for _ in range(warmup):
        _ = fold_fn(model_fn())
    torch.cuda.synchronize()

    # Benchmark
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        _ = fold_fn(model_fn())
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return (elapsed / iters) * 1000.0  # ms


@torch.no_grad()
def measure_latency_ms(model, input_shape=(128, 3, 32, 32), device="cuda", warmup=30, iters=200):
    """Measure inference latency in milliseconds."""
    model.eval()
    
    # Create random input
    x = torch.randn(input_shape, device=device)
    
    # Warmup
    for _ in range(warmup):
        _ = model(x)
    
    # Benchmark
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(iters):
        _ = model(x)
    end.record()
    
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_benchmark(device, input_shape, num_classes, warmup=30, iters=200):
    """주어진 input_shape으로 모델 빌드 후 벤치마크 실행."""
    print(f"\nBuilding models for input {input_shape}...")
    model_standard = resnet50(num_classes=num_classes).eval().to(device)

    def clone_model():
        m = resnet50(num_classes=num_classes).eval().to(device)
        m.load_state_dict(model_standard.state_dict())
        return m

    model_pytorch_fold  = fold_model_bn(clone_model())
    model_aten_fold     = fold_model_bn_cuda_aten(clone_model())
    model_naive         = fold_model_bn_cuda_naive(clone_model())
    model_tiled         = fold_model_bn_cuda_tiled(clone_model())

    # 정확성 검증 (batch=2로 가볍게)
    img_h, img_w = input_shape[2], input_shape[3]
    with torch.no_grad():
        x_test = torch.randn(2, 3, img_h, img_w, device=device)
        y_std = model_standard(x_test)
        for tag, m in [("PyTorch fold", model_pytorch_fold),
                       ("ATen fold",    model_aten_fold),
                       ("Naive",        model_naive),
                       ("Tiled",        model_tiled)]:
            diff = (m(x_test) - y_std).abs().max().item()
            status = "OK" if diff < 1e-3 else f"MISMATCH ({diff:.6f})"
            print(f"  Correctness [{tag:20s}]: {status}")

    models = [
        ("[A] Standard (Conv+BN+ReLU)",          model_standard),
        ("[B] BN Fold - PyTorch (cuDNN)",         model_pytorch_fold),
        ("[C] BN Fold - ATen/cuDNN (C++ ext)",    model_aten_fold),
        ("[D] BN Fold - CUDA Naive kernel",       model_naive),
        ("[E] BN Fold - CUDA Tiled kernel",       model_tiled),
    ]

    print("=" * 75)
    print(f"  ResNet-50 Inference Latency (ms/iter)")
    print(f"  Input: {input_shape} | Warmup: {warmup} | Iters: {iters}")
    print("=" * 75)

    results = []
    for name, model in models:
        ms = measure_latency_ms(model, input_shape=input_shape,
                                device=device, warmup=warmup, iters=iters)
        results.append((name, ms))
        print(f"  {name:45s}  {ms:8.4f} ms")

    print("-" * 75)
    print("  Speedup vs [A] Standard:")
    baseline = results[0][1]
    for i, (name, ms) in enumerate(results):
        speedup = baseline / ms
        delta = (speedup - 1) * 100
        if i == 0:
            print(f"  {name:45s}  1.00x (baseline)")
        else:
            sign = "+" if delta >= 0 else ""
            print(f"  {name:45s}  {speedup:.2f}x ({sign}{delta:.1f}%)")
    print("=" * 75)

    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 128

    print(f"Device: {device}")

    # 데이터셋별 입력 크기 설정
    # num_classes는 마지막 FC 레이어에만 영향 → 연산량 차이 무시 가능
    # 추론 속도를 결정하는 핵심은 이미지 해상도(H×W)
    datasets = [
        ("CIFAR-10/100  (32×32)",   (batch_size, 3,  32,  32), 10),
        #("Tiny ImageNet (64×64)",   (batch_size, 3,  64,  64), 200),
        #("ImageNet-1K   (224×224)", (batch_size, 3, 224, 224), 1000),
    ]

    for ds_name, input_shape, num_classes in datasets:
        print(f"\n{'#' * 75}")
        print(f"  Dataset: {ds_name}")
        print(f"{'#' * 75}")
        run_benchmark(device, input_shape, num_classes)

    # =========================================================
    # BN Folding 시간 비교: Python fold vs CUDA fold
    # =========================================================
    # folding은 입력 해상도와 무관 (weight shape만 관계), 1회만 측정
    print(f"\n{'#' * 75}")
    print(f"  BN Folding Time Comparison (model init cost)")
    print(f"{'#' * 75}")

    num_classes_fold = 10  # folding 시간은 num_classes/해상도와 무관
    def make_model():
        return resnet50(num_classes=num_classes_fold).eval().to(device)

    fold_methods = [
        ("[B] fold_model_bn (Python CPU)",      fold_model_bn),
        ("[C] fold_model_bn_cuda_aten (CUDA)",   fold_model_bn_cuda_aten),
        ("[D] fold_model_bn_cuda_naive (CUDA)",  fold_model_bn_cuda_naive),
        ("[E] fold_model_bn_cuda_tiled (CUDA)",  fold_model_bn_cuda_tiled),
    ]

    print(f"\n{'=' * 60}")
    print(f"  BN Folding Latency (ms, avg over 10 runs)")
    print(f"{'=' * 60}")

    fold_results = []
    for name, fn in fold_methods:
        ms = measure_fold_time_ms(fn, make_model, warmup=3, iters=10)
        fold_results.append((name, ms))
        print(f"  {name:45s}  {ms:8.4f} ms")

    print(f"{'-' * 60}")
    print(f"  Speedup vs [B] Python CPU fold:")
    fold_baseline = fold_results[0][1]
    for i, (name, ms) in enumerate(fold_results):
        speedup = fold_baseline / ms
        if i == 0:
            print(f"  {name:45s}  1.00x (baseline)")
        else:
            delta = (speedup - 1) * 100
            sign = "+" if delta >= 0 else ""
            print(f"  {name:45s}  {speedup:.2f}x ({sign}{delta:.1f}%)")
    print(f"{'=' * 60}")
    print("  Note: Folding은 init 시 1회만 수행. 추론 속도와 별개.")

    print("\nAll benchmarks done.")


if __name__ == '__main__':
    main()
