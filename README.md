optixrt
---

Minimal Optix ray casting library for [rotlight](https://github.com/rotlight-ir/rotlight).

## Installation

1. Download and install [OptiX™ SDK 8.0.0](https://developer.nvidia.com/designworks/optix/downloads/legacy)
1. Copy `include` and `SDK/CMake` to `./sdk/optix`
1. Build with the following command

```
pip install . && cp _skbuild/linux-x86_64-3.10/cmake-build/*.optixir optixrt/ && pip install .
```

After copying the files, the folder should look like this:

```
$ tree sdk
sdk
└── optix
    ├── include
    │   ├── internal
    │   │   ├── optix_device_impl_transformations.h
    │   │   ├── optix_device_impl.h
    │   │   └── optix_micromap_impl.h
    │   ├── optix_denoiser_tiling.h
    │   ├── optix_device.h
    │   ├── optix_function_table_definition.h
    │   ├── optix_function_table.h
    │   ├── optix_host.h
    │   ├── optix_micromap.h
    │   ├── optix_stack_size.h
    │   ├── optix_stubs.h
    │   ├── optix_types.h
    │   └── optix.h
    └── SDK
        └── CMake
            ├── CompilerInfo.cmake
            ├── ConfigCompilerFlags.cmake
            ├── CopyDLL.cmake
            ├── FindCUDA
            │   ├── make2cmake.cmake
            │   ├── parse_cubin.cmake
            │   ├── run_nvcc.cmake
            │   └── select_compute_arch.cmake
            ├── FindCUDA.cmake
            ├── FindDX.cmake
            ├── FindNVTX.cmake
            ├── FindOpenEXR.cmake
            ├── FindOptiX.cmake
            ├── FindZlibStatic.cmake
            ├── LinuxCPUInfo.cmake
            ├── Macros.cmake
            ├── ptx2cpp.cmake
            ├── sse_support.h.in
            └── testmain.c
```
