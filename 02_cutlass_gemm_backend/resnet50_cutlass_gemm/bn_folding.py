"""
BatchNorm Folding Utilities

Folds BatchNorm layers into Conv layers for inference optimization.
This eliminates BatchNorm overhead during inference.

Supports both PyTorch CPU implementation and CUDA-accelerated implementation.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

# Try to import CUDA extension if available
try:
    import bn_folding_cuda
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False
    print("Warning: bn_folding_cuda extension not available. Using CPU implementation only.")


def _to_cuda(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Move tensor to CUDA only if not already there. Returns None as-is."""
    if t is None:
        return None
    return t if t.is_cuda else t.cuda()


def _fold_params_cuda(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold BN into Conv using CUDA kernel.

    Temporarily moves tensors to CUDA for the kernel, then returns results
    on the **same device as conv.weight** so that the folded parameters
    don't break a model that hasn't been moved to GPU yet.
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA extension not available.")

    src_device = conv.weight.data.device          # remember original device

    conv_weight = _to_cuda(conv.weight.data)
    # C++ fold_bn_into_conv expects a Tensor (not None) for conv_bias.
    # When bias=False (typical in ResNet), pass zeros — mathematically equivalent.
    conv_bias = _to_cuda(conv.bias.data) if conv.bias is not None else \
        torch.zeros(conv.out_channels, device=conv_weight.device)
    bn_gamma = _to_cuda(bn.weight.data)
    bn_beta = _to_cuda(bn.bias.data)
    bn_mean = _to_cuda(bn.running_mean)
    bn_var = _to_cuda(bn.running_var)

    folded_weight, folded_bias = bn_folding_cuda.fold_bn_into_conv(
        conv_weight, conv_bias, bn_gamma, bn_beta, bn_mean, bn_var, bn.eps
    )

    # Move back to original device so parameters follow model.to(device)
    return folded_weight.to(src_device), folded_bias.to(src_device)


def _find_conv_bn_pairs(model: nn.Module):
    """Find Conv+BN pairs by checking adjacent children in each parent's _modules.

    More robust than named_modules() DFS adjacency, which can break when
    container modules (Sequential, Bottleneck) sit between siblings in the
    traversal order.

    Returns:
        List of (conv_full_name, bn_full_name, conv_module, bn_module)
    """
    pairs = []
    for parent_name, parent_module in model.named_modules():
        children = list(parent_module._modules.items())
        for i in range(len(children) - 1):
            c_name, c_mod = children[i]
            b_name, b_mod = children[i + 1]
            if isinstance(c_mod, nn.Conv2d) and isinstance(b_mod, nn.BatchNorm2d):
                conv_full = f"{parent_name}.{c_name}" if parent_name else c_name
                bn_full = f"{parent_name}.{b_name}" if parent_name else b_name
                pairs.append((conv_full, bn_full, c_mod, b_mod))
    return pairs


def _replace_module(model: nn.Module, full_name: str, new_module: nn.Module):
    """Replace a submodule in model by its dot-separated full name."""
    parts = full_name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def fold_bn_into_conv_cpu(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold BatchNorm parameters into Conv2d layer (pure PyTorch, CPU-safe).

    BN operation: y = gamma * (x - mean) / sqrt(var + eps) + beta
    Folded into conv: y = conv(x) * scale + bias
    where:
        scale = gamma / sqrt(var + eps)
        bias = beta - gamma * mean / sqrt(var + eps)

    Note: Named `_cpu` to distinguish from the CUDA C++ binding
    ``bn_folding_cuda.fold_bn_into_conv``.
    """
    # Get BN parameters
    bn_mean = bn.running_mean
    bn_var = bn.running_var
    bn_gamma = bn.weight
    bn_beta = bn.bias
    bn_eps = bn.eps
    
    # Calculate folded parameters
    bn_std = torch.sqrt(bn_var + bn_eps)
    scale = bn_gamma / bn_std
    
    # Create new conv with bias
    new_conv = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=True,  # Enable bias
        padding_mode=conv.padding_mode
    )
    
    # Fold BN into conv weights
    # conv.weight shape: [out_channels, in_channels, H, W]
    new_conv.weight.data = conv.weight.data * scale.view(-1, 1, 1, 1)
    
    # Fold BN into conv bias
    if conv.bias is not None:
        new_conv.bias.data = (conv.bias.data - bn_mean) * scale + bn_beta
    else:
        new_conv.bias.data = (0 - bn_mean) * scale + bn_beta
    
    return new_conv


def fold_model_bn(model: nn.Module) -> nn.Module:
    """
    Fold all BatchNorm layers into preceding Conv layers in the model.
    
    Args:
        model: PyTorch model with Conv+BN patterns
        
    Returns:
        Model with folded BN layers
    """
    model.eval()  # Set to eval mode
    
    conv_bn_pairs = _find_conv_bn_pairs(model)

    for conv_name, bn_name, conv, bn in conv_bn_pairs:
        _replace_module(model, conv_name, fold_bn_into_conv_cpu(conv, bn))
        _replace_module(model, bn_name, nn.Identity())

    return model


class BNFoldedConvReLU_Naive(nn.Module):
    """Custom Conv module using naive CUDA kernel with folded BN parameters.
    
    Args:
        conv: Conv2d layer to fold BN into
        bn: BatchNorm2d layer to fold
        apply_relu: Whether to fuse ReLU into the kernel (default: False for safety)
    """
    
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, apply_relu: bool = False):
        super().__init__()
        if not CUDA_AVAILABLE:
            raise RuntimeError("CUDA extension not available.")
        
        # Fold BN into conv parameters using CUDA kernel
        folded_weight, folded_bias = _fold_params_cuda(conv, bn)
        
        self.folded_weight = nn.Parameter(folded_weight, requires_grad=False)
        self.folded_bias = nn.Parameter(folded_bias, requires_grad=False)
        self.stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
        self.padding = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        self.apply_relu = apply_relu
        
    def forward(self, x):
        return bn_folding_cuda.bn_folded_conv_relu_naive(
            x, self.folded_weight, self.folded_bias, self.stride, self.padding,
            self.apply_relu
        )


class BNFoldedConvReLU_Tiled(nn.Module):
    """Custom Conv module using tiled CUDA kernel with folded BN parameters.
    
    Args:
        conv: Conv2d layer to fold BN into
        bn: BatchNorm2d layer to fold
        apply_relu: Whether to fuse ReLU into the kernel (default: False for safety)
    """
    
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, apply_relu: bool = False):
        super().__init__()
        if not CUDA_AVAILABLE:
            raise RuntimeError("CUDA extension not available.")
        
        # Fold BN into conv parameters using CUDA kernel
        folded_weight, folded_bias = _fold_params_cuda(conv, bn)
        
        self.folded_weight = nn.Parameter(folded_weight, requires_grad=False)
        self.folded_bias = nn.Parameter(folded_bias, requires_grad=False)
        self.stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
        self.padding = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        self.apply_relu = apply_relu
        
    def forward(self, x):
        return bn_folding_cuda.bn_folded_conv_relu_tiled(
            x, self.folded_weight, self.folded_bias, self.stride, self.padding,
            self.apply_relu
        )


class BNFoldedConv_ATen(nn.Module):
    """Conv module: folded BN params + ATen/cuDNN conv. NO ReLU.

    ★ 핵심 실험 경로 (Folded + cuDNN conv) ★
    Standard (Conv+BN eval) 대비 BN 제거 순수 효과를 공정하게 측정.
      - __init__: CUDA 커널로 BN params → folded weight/bias (1회, 캐시)
      - forward:  at::conv2d (cuDNN) → Standard와 동일한 conv 백엔드
      - ReLU는 이 모듈 밖에서 원래 모델의 nn.ReLU이 처리

    Note: _fold_params_cuda가 결과를 원본 device에 맞춰 반환하므로,
    folding 후 model.cuda() 해도 안전합니다.
    """
    
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        super().__init__()
        if not CUDA_AVAILABLE:
            raise RuntimeError("CUDA extension not available.")
        
        # Fold BN into conv parameters using CUDA kernel (1회, 캐시)
        folded_weight, folded_bias = _fold_params_cuda(conv, bn)
        
        self.folded_weight = nn.Parameter(folded_weight, requires_grad=False)
        self.folded_bias = nn.Parameter(folded_bias, requires_grad=False)
        self.stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
        self.padding = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        
    def forward(self, x):
        return bn_folding_cuda.bn_folded_conv_aten(
            x, self.folded_weight, self.folded_bias, self.stride, self.padding
        )


def _fold_and_replace(model: nn.Module, module_cls, **cls_kwargs) -> nn.Module:
    """Generic fold-and-replace: find Conv+BN pairs, wrap with module_cls, replace in model."""
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA extension not available.")
    model.eval()
    for conv_name, bn_name, conv, bn in _find_conv_bn_pairs(model):
        _replace_module(model, conv_name, module_cls(conv, bn, **cls_kwargs))
        _replace_module(model, bn_name, nn.Identity())
    return model


def fold_model_bn_cuda_naive(model: nn.Module) -> nn.Module:
    """Fold BN + hand-written naive CUDA conv kernel (교육용 비교군).

    Conv+BN → BNFoldedConvReLU_Naive (apply_relu=False) + Identity.
    ReLU는 원래 모델의 nn.ReLU이 그대로 처리.
    """
    return _fold_and_replace(model, BNFoldedConvReLU_Naive, apply_relu=False)


def fold_model_bn_cuda_tiled(model: nn.Module) -> nn.Module:
    """Fold BN + hand-written tiled CUDA conv kernel (교육용 비교군).

    Conv+BN → BNFoldedConvReLU_Tiled (apply_relu=False) + Identity.
    ReLU는 원래 모델의 nn.ReLU이 그대로 처리.
    """
    return _fold_and_replace(model, BNFoldedConvReLU_Tiled, apply_relu=False)


def fold_model_bn_cuda_aten(model: nn.Module) -> nn.Module:
    """★ Primary benchmark path: Fold BN + cuDNN conv.

    실험 우선순위:
      1) Standard  : 기존 Conv+BN (eval)           — 베이스라인
      2) 이 함수 : fold_model_bn_cuda_aten()      — BN 제거 순수 효과
      3) (옵션)     : naive/tiled custom conv        — 교육용 비교군

    동작:
      - BN 파라미터를 Conv에 fold (CUDA 커널, init 1회)
      - Conv 연산은 cuDNN에 위임 (Standard와 동일한 conv 엔진)
      - 차이: BN 레이어가 없어짐 → 순수 BN 제거 효과만 측정

    Device 안전:
      folding은 CUDA 커널을 사용하지만, 결과 파라미터는 원본 device에
      맞춰 저장되므로 model.cuda() 전후 어디서든 호출 가능.
      (forward는 CUDA 입력 필요 → 실행 전 model.cuda() 필수)

    Args:
        model: PyTorch model with Conv+BN patterns

    Returns:
        Model using BNFoldedConv_ATen modules
    """
    return _fold_and_replace(model, BNFoldedConv_ATen)


# ============================================================
# CUTLASS GEMM-based 1×1 Conv + bias [+ ReLU]
# ============================================================

class BNFoldedConv_CUTLASS(nn.Module):
    """1×1 Conv via CUTLASS GEMM with fused bias [+ ReLU] in epilogue.

    핵심:
      - K=1, stride=1 전용 → CUTLASS GEMM으로 처리 (Tensor Core 활용)
      - Epilogue에서 bias add + (optional) ReLU 퓨전 → 별도 커널 불필요
      - K≠1 or stride≠1인 경우 → ATen/cuDNN conv에 fallback

    GEMM 매핑:
      A [M, K] = input NHWC reshaped (M=N*H*W, K=Cin)  RowMajor
      B [K, N] = weight [Cout, Cin] viewed as ColumnMajor
      D [M, N] = output (M=N*H*W, N=Cout)  RowMajor
      bias [Cout] → per-column broadcast (C matrix with stride=0)

    apply_relu=False: ReLU는 모델의 원래 nn.ReLU이 처리 (기존 패턴 유지)
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, apply_relu: bool = False):
        super().__init__()
        if not CUDA_AVAILABLE:
            raise RuntimeError("CUDA extension not available.")

        # Fold BN into conv parameters (1회, 캐시)
        folded_weight, folded_bias = _fold_params_cuda(conv, bn)

        self.folded_weight = nn.Parameter(folded_weight, requires_grad=False)
        self.folded_bias = nn.Parameter(folded_bias, requires_grad=False)
        self.stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
        self.padding = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        self.apply_relu = apply_relu

        # K=1, stride=1 이면 CUTLASS GEMM 사용, 아니면 ATen/cuDNN fallback
        K = conv.kernel_size[0] if isinstance(conv.kernel_size, tuple) else conv.kernel_size
        self.use_cutlass = (K == 1 and self.stride == 1)

    def forward(self, x):
        if self.use_cutlass:
            # CUTLASS GEMM requires channels_last (NHWC) input
            if not x.is_contiguous(memory_format=torch.channels_last):
                x = x.contiguous(memory_format=torch.channels_last)
            return bn_folding_cuda.conv1x1_cutlass(
                x, self.folded_weight, self.folded_bias,
                self.stride, self.apply_relu
            )
        else:
            # Fallback: ATen/cuDNN conv + optional ReLU
            out = torch.nn.functional.conv2d(
                x, self.folded_weight, self.folded_bias,
                stride=self.stride, padding=self.padding
            )
            if self.apply_relu:
                out = torch.relu_(out)
            return out


def fold_model_bn_cutlass(model: nn.Module) -> nn.Module:
    """Fold BN + CUTLASS GEMM for 1×1 conv (K=1,stride=1).

    K=1 & stride=1 레이어 → CUTLASS GEMM epilogue에서 bias+ReLU 퓨전
    K≠1 or stride≠1 → ATen/cuDNN fallback (내부 자동 판단)

    ResNet-50 기준:
      - conv1 (K=7): fallback
      - Bottleneck conv1 (K=1,s=1): CUTLASS ✓
      - Bottleneck conv2 (K=3): fallback
      - Bottleneck conv3 (K=1,s=1): CUTLASS ✓
      - downsample conv (K=1,s=2): fallback (stride=2)
      → 전체 53개 conv 중 ~32개가 CUTLASS 경로
    """
    return _fold_and_replace(model, BNFoldedConv_CUTLASS, apply_relu=False)

