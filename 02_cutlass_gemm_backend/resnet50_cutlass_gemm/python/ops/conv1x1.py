"""
conv1x1.py — CUTLASS 1×1 Conv Python wrapper

channels_last 변환은 이 레이어에서 '한 번만' 수행하고,
weight packing은 __init__ 시 캐시하여 forward마다 재변환하지 않는다.

사용법:
    conv = CutlassConv1x1(
        folded_weight,   # [Cout, Cin, 1, 1]
        folded_bias,     # [Cout]
        apply_relu=True,
        apply_tf32=True,           # TF32 TensorOp (SM80+)
        return_channels_last=True, # 출력 channels_last 유지 (권장)
    )
    # 최초 한 번 channels_last 변환
    x = x.to(memory_format=torch.channels_last)
    y = conv(x)
"""

from __future__ import annotations

import torch
import torch.nn as nn

# build/install 후 import
import bn_folding_cuda  # type: ignore[import-untyped]


class CutlassConv1x1(nn.Module):
    """CUTLASS GEMM-based 1×1 Conv with fused bias + optional ReLU.

    Parameters
    ----------
    folded_weight : Tensor [Cout, Cin, 1, 1]  (BN-folded)
    folded_bias   : Tensor [Cout]              (BN-folded)
    apply_relu    : bool   — epilogue에서 ReLU 퓨전
    apply_tf32    : bool   — True: TF32 TensorOp (SM80+), False: FP32 SIMT
    return_channels_last : bool — True: 출력 channels_last stride 유지 (기본·권장)
    """

    def __init__(
        self,
        folded_weight: torch.Tensor,
        folded_bias: torch.Tensor,
        apply_relu: bool = False,
        apply_tf32: bool = False,
        return_channels_last: bool = True,
    ) -> None:
        super().__init__()

        assert folded_weight.dim() == 4 and folded_weight.shape[2:] == (1, 1), \
            "weight must be [Cout, Cin, 1, 1]"
        assert folded_bias.dim() == 1 and folded_bias.shape[0] == folded_weight.shape[0], \
            "bias must be [Cout]"

        # Weight packing: [Cout,Cin,1,1] → [Cout,Cin] 2-D contiguous (한 번만)
        self.register_buffer(
            "packed_weight",
            bn_folding_cuda.conv1x1_cutlass_pack_weight(
                folded_weight.cuda().float().contiguous()
            ),
        )
        self.register_buffer(
            "bias",
            folded_bias.cuda().float().contiguous(),
        )

        self.apply_relu = apply_relu
        self.apply_tf32 = apply_tf32
        self.return_channels_last = return_channels_last

    # -----------------------------------------------------------------
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [N, Cin, H, W]  — **must** be channels_last contiguous.
            호출자가 x = x.to(memory_format=torch.channels_last) 한 뒤 전달.

        Returns
        -------
        Tensor [N, Cout, H, W]
            return_channels_last=True → channels_last stride
            return_channels_last=False → NCHW contiguous
        """
        assert x.is_cuda and x.dtype == torch.float32, \
            "input must be CUDA float32"
        # 안전장치: 아직 channels_last가 아니면 여기서 한 번 변환
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)

        return bn_folding_cuda.conv1x1_cutlass_packed(
            x,
            self.packed_weight,
            self.bias,
            self.apply_relu,
            self.apply_tf32,
            self.return_channels_last,
        )


# =====================================================================
# 편의 함수 (functional interface)
# =====================================================================
def conv1x1_cutlass(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    stride: int = 1,
    apply_relu: bool = False,
    apply_tf32: bool = False,
    return_channels_last: bool = True,
) -> torch.Tensor:
    """Functional wrapper — weight [Cout,Cin,1,1], bias [Cout].

    channels_last 변환이 필요하면 여기서 수행.
    반복 호출 시에는 CutlassConv1x1 모듈을 사용하여 packed weight를 캐시할 것.
    """
    if not input.is_contiguous(memory_format=torch.channels_last):
        input = input.contiguous(memory_format=torch.channels_last)

    return bn_folding_cuda.conv1x1_cutlass(
        input,
        weight,
        bias,
        stride,
        apply_relu,
        apply_tf32,
        return_channels_last,
    )


# =====================================================================
# 사용 예시 (ResNet 파이프라인)
# =====================================================================
if __name__ == "__main__":
    # ---- 파라미터 준비 ----
    Cout, Cin, H, W, N = 256, 64, 56, 56, 1
    weight = torch.randn(Cout, Cin, 1, 1, device="cuda")
    bias = torch.randn(Cout, device="cuda")

    # ---- 모듈 방식 (권장) ----
    conv = CutlassConv1x1(weight, bias, apply_relu=True, apply_tf32=True)
    conv = conv.cuda()

    x = torch.randn(N, Cin, H, W, device="cuda")
    x = x.to(memory_format=torch.channels_last)      # 한 번만 변환

    y = conv(x)
    print(f"Module output: {y.shape}, cl={y.is_contiguous(memory_format=torch.channels_last)}")

    # ---- Functional 방식 ----
    y2 = conv1x1_cutlass(x, weight, bias, apply_relu=True, apply_tf32=False)
    print(f"Functional output: {y2.shape}")

    # ---- SIMT vs TF32 정확도 비교 ----
    y_simt = conv1x1_cutlass(x, weight, bias, apply_relu=False, apply_tf32=False)
    y_tf32 = conv1x1_cutlass(x, weight, bias, apply_relu=False, apply_tf32=True)
    diff = (y_simt - y_tf32).abs()
    print(f"SIMT vs TF32 max diff: {diff.max().item():.6e}, "
          f"mean diff: {diff.mean().item():.6e}")
