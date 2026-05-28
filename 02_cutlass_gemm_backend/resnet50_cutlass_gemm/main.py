"""
ResNet-50 Inference Speed Comparison: Standard vs BN Folding

비교 구조:
  [A] Standard              : Conv(cuDNN) + BN + ReLU           ← baseline
  [B] BN Fold - PyTorch     : Conv(cuDNN, folded) + ReLU        ← Python fold
  [E] CUDA Tiled kernel     : hand-written conv + smem (folded) ← 교육용
  [F] CUTLASS GEMM          : 1×1 conv → GEMM + bias+ReLU epilogue (K≠1→cuDNN fallback)

핵심: A vs B → 동일 cuDNN conv에서 BN 레이어만 빠짐 → 순수 BN overhead 측정
      E → hand-written tiled CUDA conv 성능 확인
      F → K=1 conv를 Tensor Core GEMM으로 대체 + epilogue 퓨전
"""

import torch

from model import resnet50
from bn_folding import (
    fold_model_bn,
    fold_model_bn_cuda_tiled,
    fold_model_bn_cutlass,
)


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

    model_pytorch_fold = fold_model_bn(clone_model())
    model_tiled        = fold_model_bn_cuda_tiled(clone_model())
    model_cutlass      = fold_model_bn_cutlass(clone_model())

    # 정확성 검증 (batch=2로 가볍게)
    img_h, img_w = input_shape[2], input_shape[3]
    with torch.no_grad():
        x_test = torch.randn(2, 3, img_h, img_w, device=device)
        y_std = model_standard(x_test)
        for tag, m in [("PyTorch fold", model_pytorch_fold),
                       ("Tiled",        model_tiled),
                       ("CUTLASS",      model_cutlass)]:
            diff = (m(x_test) - y_std).abs().max().item()
            status = "OK" if diff < 1e-3 else f"MISMATCH ({diff:.6f})"
            print(f"  Correctness [{tag:20s}]: {status}")

    models = [
        ("[A] Standard (Conv+BN+ReLU)",          model_standard),
        ("[B] BN Fold - PyTorch (cuDNN)",         model_pytorch_fold),
        ("[C] BN Fold - CUDA Tiled kernel",       model_tiled),
        ("[D] BN Fold - CUTLASS GEMM (K=1)",      model_cutlass),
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
        ("Tiny ImageNet (64×64)",   (batch_size, 3,  64,  64), 200),
        ("ImageNet-1K   (224×224)", (batch_size, 3, 224, 224), 1000),
    ]

    for ds_name, input_shape, num_classes in datasets:
        print(f"\n{'#' * 75}")
        print(f"  Dataset: {ds_name}")
        print(f"{'#' * 75}")
        run_benchmark(device, input_shape, num_classes)

    print("\nAll benchmarks done.")


if __name__ == '__main__':
    main()
