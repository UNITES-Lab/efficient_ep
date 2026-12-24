import os
from typing import Any, Dict, Mapping
from setuptools import find_packages, setup

try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("No module named 'torch'. `torch` is required to install `hexa_moe`.",) from e

_PACKAGE_NAME = 'hexa_moe'
_REPO_REAL_PATH = os.path.dirname(os.path.realpath(__file__))
_PACKAGE_REAL_PATH = os.path.join(_REPO_REAL_PATH, _PACKAGE_NAME)

version_path = os.path.join(_PACKAGE_REAL_PATH, '_version.py')
with open(version_path, encoding='utf-8') as f:
    version_globals: Dict[str, Any] = {}
    version_locals: Mapping[str, object] = {}
    content = f.read()
    exec(content, version_globals, version_locals)
    repo_version = version_locals['__version__']

classifiers = [
    'Programming Language :: Python :: 3',
    'Programming Language :: Python :: 3.9',
    'Programming Language :: Python :: 3.10',
    'Programming Language :: Python :: 3.11',
    'Programming Language :: Python :: 3.12',
    'Programming Language :: Python :: 3.13',
    'Operating System :: Unix',
]

install_requires = [
    'numpy>=1.21.5',
    'packaging>=21.3.0',
    'torch>=2.4.0',
    'triton>=3.0.0',
]

cmdclass = {'build_ext': BuildExtension}
nvcc_flags = ['--ptxas-options=-v', '--optimize=2']

if os.environ.get('TORCH_CUDA_ARCH_LIST'):
    device_capability = ''
else:
    device_capability_tuple = torch.cuda.get_device_capability()
    device_capability = f'{device_capability_tuple[0]}{device_capability_tuple[1]}'

if device_capability:
    nvcc_flags.append(
        f'--generate-code=arch=compute_{device_capability},code=sm_{device_capability}',
    )

ext_modules = [
    CUDAExtension(
        'hexa_moe_ops',
        ['csrc/ops.cu'],
        include_dirs=['csrc'],
        extra_compile_args={
            'cxx': ['-fopenmp'],
            'nvcc': nvcc_flags,
        },
    ),
]

setup(
    name=_PACKAGE_NAME,
    version=repo_version,
    description='hexa_moe',
    classifiers=classifiers,
    packages=find_packages(exclude=['tests*', 'third_party*', 'yamls*', 'exp*', '.github*']),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    install_requires=install_requires,
    python_requires='>=3.9',
    package_data={_PACKAGE_NAME: ['py.typed']},
)