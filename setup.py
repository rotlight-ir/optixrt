from pathlib import Path

import torch
from skbuild import setup


setup_root = Path(__file__).parent
torch_root = Path(torch.__file__).parent
cmake_args = [
    f"-DCMAKE_PREFIX_PATH={torch_root}",
    f"-DOptiX_INSTALL_DIR={setup_root}/sdk/optix",
    "-DCMAKE_BUILD_TYPE=Release",
]

setup(
    name="optixrt",
    version="0.0.1",
    description="Ray Tracing with Optix",
    license="MIT",
    packages=["optixrt"],
    cmake_args=cmake_args,
    package_data={
        "optixrt": ["optixrt_ext_generated_tracer.cu.optixir"],
    }
)
