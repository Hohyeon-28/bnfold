# ResNet-50 CUDA Optimization Project

CUDA 최적화된 ResNet-50 추론(inference) 구현입니다. BatchNorm folding을 통한 inference 가속화를 지원합니다.

## 프로젝트 구조

```
resnet50/
├── main.py              # 추론 및 벤치마크 스크립트
├── model.py             # ResNet-50 모델 정의
├── bn_folding.py        # BatchNorm folding 유틸리티 (Python)
├── setup.py             # CUDA extension 빌드 스크립트
├── README.md            # 프로젝트 문서
└── cuda/
    └── bn_folding_cuda.cu  # CUDA 커널 구현 (선택사항)
```

## 파일 설명

### 1. `model.py`
- ResNet-50 아키텍처 정의
- Bottleneck 블록 구현
- 표준 PyTorch 모델

### 2. `bn_folding.py`
- **BatchNorm을 Conv layer에 fold하는 유틸리티**
- 추론 전에 한 번 실행하여 모델 구조 최적화
- Python으로 구현 (CUDA 없이도 사용 가능)
- 주요 함수:
  - `fold_bn_into_conv()`: 단일 Conv+BN 레이어 fold
  - `fold_model_bn()`: 전체 모델의 모든 Conv+BN 쌍 fold
  - `get_conv_bn_params()`: CUDA 커널용 파라미터 추출

### 3. `cuda/bn_folding_cuda.cu` (선택사항)
- CUDA 커널로 구현된 추가 최적화
- Fused Conv+BN+ReLU 연산
- 더 높은 성능을 위한 GPU 커널

### 4. `main.py`
- **추론 전용 스크립트** (학습 기능 없음)
- 정확도 평가 모드
- 성능 벤치마크 모드
- BN folding 전/후 성능 비교

## 설치

### 기본 요구사항
```bash
pip install torch torchvision
```

### CUDA Extension 빌드 (선택사항, 추가 최적화)

**중요: RAM 부족 방지**
Ninja 빌드 시스템이 너무 많은 병렬 컴파일 작업을 실행하면 서버 RAM을 모두 소모할 수 있습니다.
반드시 병렬 작업 수를 제한하여 설치하세요:

```bash
# RAM 부족 방지 - 병렬 작업 수 제한 (권장)
MAX_JOBS=4 pip install -e . --no-build-isolation

# 또는 setup.py로 설치
MAX_JOBS=4 python setup.py install

# 개발 모드
MAX_JOBS=4 python setup.py develop
```

> **참고**: 
> - `MAX_JOBS=4`: 병렬 작업 수를 4개로 제한 (서버 RAM에 따라 조절)
> - `--no-build-isolation`: 빌드 격리를 비활성화하여 메모리 사용량 감소
> - 설정하지 않으면 CPU 코어 수만큼 병렬 작업이 실행되어 메모리 부족으로 서버가 먹통될 수 있습니다.

설치 후 Python에서 사용:
```python
import bn_folding_cuda
# 사용 가능한 함수들:
# - bn_folding_cuda.fold_bn_into_conv()
# - bn_folding_cuda.bn_folded_conv_relu_naive()
# - bn_folding_cuda.bn_folded_conv_relu_tiled()
```

## 사용법

### 1. 정확도 평가
```bash
# 표준 추론으로 정확도 평가
python main.py --mode evaluate --checkpoint resnet50_best.pth --dataset cifar10

# BN folding 적용하여 정확도 평가 (결과는 동일해야 함)
python main.py --mode evaluate --checkpoint resnet50_best.pth --bn-folding
```

### 2. 성능 벤치마크
```bash
# BN folding 전/후 성능 비교
python main.py --mode benchmark --checkpoint resnet50_best.pth

# BN folding만 테스트
python main.py --mode benchmark --checkpoint resnet50_best.pth --bn-folding
```

### 3. 배치 크기 조정
```bash
python main.py --mode benchmark --checkpoint resnet50_best.pth --batch-size 256
```

## BatchNorm Folding 설명

### 개념
Inference 시 BatchNorm 연산을 Conv layer에 흡수시켜 연산량을 줄입니다.

```
기존: Conv → BN → ReLU
최적화: FusedConv (BN이 fold됨) → ReLU
```

### 수식
```
BN: y = gamma * (x - mean) / sqrt(var + eps) + beta

Folded Conv:
  weight' = weight * gamma / sqrt(var + eps)
  bias' = (bias - mean) * gamma / sqrt(var + eps) + beta
```

### 효과
- BatchNorm 연산 제거로 메모리 대역폭 감소
- Kernel fusion으로 GPU 활용도 향상
- 일반적으로 1.2~1.5x 속도 향상

## CUDA 최적화 TODO

현재 구현된 기능:
- [x] PyTorch 모델 정의
- [x] Python BN folding
- [x] CUDA BN folding kernel
- [x] 학습 스크립트
- [x] 벤치마크 스크립트

추가 최적화 가능:
- [ ] Shared memory 활용
- [ ] Tensor Core 사용 (mixed precision)
- [ ] Im2col + GEMM 최적화
- [ ] Winograd convolution
- [ ] 다중 스트림 활용
- [ ] cudnn 통합

## 성능 측정 결과 예시

```bash
python main.py --mode benchmark --checkpoint resnet50_best.pth
```

예상 출력:
```
=== Benchmarking Standard Inference ===
Warming up...
Total samples: 10000
Elapsed time: 22.156s
Throughput: 451.32 samples/sec
Latency: 2.216 ms/sample

=== Now testing with BN Folding ===
Warming up...
Total samples: 10000
Elapsed time: 16.321s
Throughput: 612.87 samples/sec
Latency: 1.632 ms/sample

=== Performance Comparison ===
Standard inference: 451.32 samples/sec
BN folding inference: 612.87 samples/sec
Speedup: 1.36x
```

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
```

**선택사항 (CUDA kernel 사용 시):**
```
cuda-toolkit>=11.8
```

## 참고사항

- **이 프로젝트는 추론(inference) 전용입니다**
- 학습된 체크포인트가 필요합니다
- BN folding은 추론 성능을 향상시키지만 학습에는 사용할 수 없습니다
- CUDA 커널은 선택사항이며, Python만으로도 BN folding 효과를 볼 수 있습니다

## 참고문헌

1. He et al. "Deep Residual Learning for Image Recognition" (2015)
2. Jacob et al. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (2017)

