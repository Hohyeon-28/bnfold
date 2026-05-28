from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# CUTLASS include path — submodule at third_party/cutlass
CUTLASS_HOME = os.environ.get('CUTLASS_HOME',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party', 'cutlass'))
CUTLASS_INCLUDE = os.path.join(CUTLASS_HOME, 'include')

setup(
    name='bn_folding_cuda',
    ext_modules=[
        CUDAExtension(
            name='bn_folding_cuda',
            sources=[
                'cuda/bn_folding_cuda.cu',
                'cuda/conv1x1_cutlass.cu',
            ],
            include_dirs=[
                CUTLASS_INCLUDE,
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3',
                    '--use_fast_math',
                    '-arch=sm_86',  # RTX 3090 (Ampere)
                    '-gencode=arch=compute_86,code=sm_86',  # RTX 3090, 3080, 3070, etc.
                    '-gencode=arch=compute_80,code=sm_80',  # A100 (optional)
                    '-gencode=arch=compute_75,code=sm_75',  # RTX 20 series (optional)
                    '-std=c++17',                            # CUTLASS requires C++17
                ]
            }
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
