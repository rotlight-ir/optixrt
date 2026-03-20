#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include <torch/extension.h>
#include <string>

namespace optixrt {
struct OptixContext {
    OptixDeviceContext context = nullptr;

    OptixTraversableHandle gas_handle = 0;
    CUdeviceptr gas_output_buffer = 0;

    OptixModule ptx_module = nullptr;
    OptixPipelineCompileOptions pipeline_compile_options = {};
    OptixPipeline pipeline = nullptr;

    OptixProgramGroup rt_raygen_group = nullptr;
    OptixProgramGroup rt_miss_group = nullptr;
    OptixProgramGroup rt_hit_group = nullptr;

    CUstream stream = 0;
    OptixShaderBindingTable sbt = {};
};

struct RayTraceResult {
    torch::Tensor triangles;
    torch::Tensor uvs;
    torch::Tensor rays_t;
};

class RayTracer {
    public:
    RayTracer(const std::string &optix_file);
    void initialize();
    void destroy();
    void setTriangles(torch::Tensor &vertices, torch::Tensor &indices);
    RayTraceResult trace(torch::Tensor &rays_o, torch::Tensor &rays_d, float tmin, float tmax);

    private:
    OptixContext optix;
    void createModule();
    void createProgramGroups();
    void createPipeline();
    void createSBT();
    void clearGAS();

    std::string optix_file;
};
}
