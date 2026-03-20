#include <cuda_runtime.h>
#include <fstream>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <torch/extension.h>

#include "optixrt.h"
#include "rt.h"
#include "utils.h"

template <typename T> struct Record {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

typedef Record<RayGenData> RayGenRecord;
typedef Record<MissData> MissRecord;
typedef Record<HitGroupData> HitGroupRecord;

namespace optixrt {

static void context_log_cb(unsigned int level, const char *tag, const char *message, void *) {
    fprintf(stderr, "[%2d][%12s]: %s\n", (int)level, tag, message);
}

RayTracer::RayTracer(const std::string &optix_file) : optix_file(optix_file) {}

void RayTracer::createModule() {
    OptixModuleCompileOptions module_compile_options = {};
#ifdef DEBUG
    std::cout << "THIS IS A DEBUG BUILD" << std::endl;
    module_compile_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
    module_compile_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
#endif

    auto &state = this->optix;
    state.pipeline_compile_options.usesMotionBlur = false;
    state.pipeline_compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    state.pipeline_compile_options.numPayloadValues = 4;
    state.pipeline_compile_options.numAttributeValues = 2;
    state.pipeline_compile_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    state.pipeline_compile_options.pipelineLaunchParamsVariableName = "params";
    state.pipeline_compile_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    size_t inputSize = 0;
    std::ifstream file(this->optix_file, std::ios::binary);
    if (!file.good()) {
        throw Exception("Failed to read optixir");
    }
    std::string data;
    std::vector<unsigned char> buffer = std::vector<unsigned char>(std::istreambuf_iterator<char>(file), {});
    data.assign(buffer.begin(), buffer.end());

    inputSize = data.size();
    OPTIX_CHECK_LOG(optixModuleCreate(
        state.context,
        &module_compile_options,
        &state.pipeline_compile_options,
        data.c_str(),
        inputSize,
        LOG,
        &LOG_SIZE,
        &state.ptx_module
    ));
}

void RayTracer::createProgramGroups() {
    auto &state = this->optix;
    OptixProgramGroupOptions program_group_options = {};

    {
        OptixProgramGroupDesc raygen_prog_group_desc = {};
        raygen_prog_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        raygen_prog_group_desc.raygen.module = state.ptx_module;
        raygen_prog_group_desc.raygen.entryFunctionName = "__raygen__rt";

        OPTIX_CHECK_LOG(optixProgramGroupCreate(
            state.context,
            &raygen_prog_group_desc,
            1, // num program groups
            &program_group_options,
            LOG,
            &LOG_SIZE,
            &state.rt_raygen_group
        ));
    }

    {
        OptixProgramGroupDesc miss_prog_group_desc = {};
        miss_prog_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        miss_prog_group_desc.miss.module = state.ptx_module;
        miss_prog_group_desc.miss.entryFunctionName = "__miss__rt";
        OPTIX_CHECK_LOG(optixProgramGroupCreate(
            state.context,
            &miss_prog_group_desc,
            1, // num program groups
            &program_group_options,
            LOG,
            &LOG_SIZE,
            &state.rt_miss_group
        ));
    }

    {
        OptixProgramGroupDesc hit_prog_group_desc = {};
        hit_prog_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hit_prog_group_desc.hitgroup.moduleCH = state.ptx_module;
        hit_prog_group_desc.hitgroup.entryFunctionNameCH = "__closesthit__rt";
        OPTIX_CHECK_LOG(optixProgramGroupCreate(
            state.context,
            &hit_prog_group_desc,
            1, // num program groups
            &program_group_options,
            LOG,
            &LOG_SIZE,
            &state.rt_hit_group
        ));
    }
}

void RayTracer::createPipeline() {
    auto &state = this->optix;
    OptixProgramGroup program_groups[] = {
        state.rt_raygen_group,
        state.rt_miss_group,
        state.rt_hit_group,
    };

    OptixPipelineLinkOptions pipeline_link_options = {};
    pipeline_link_options.maxTraceDepth = 2;

    OPTIX_CHECK_LOG(optixPipelineCreate(
        state.context,
        &state.pipeline_compile_options,
        &pipeline_link_options,
        program_groups,
        sizeof(program_groups) / sizeof(program_groups[0]),
        LOG,
        &LOG_SIZE,
        &state.pipeline
    ));

    // We need to specify the max traversal depth.  Calculate the stack sizes, so we can specify all
    // parameters to optixPipelineSetStackSize.
    OptixStackSizes stack_sizes = {};
    OPTIX_CHECK(optixUtilAccumulateStackSizes(state.rt_raygen_group, &stack_sizes, state.pipeline));
    OPTIX_CHECK(optixUtilAccumulateStackSizes(state.rt_miss_group, &stack_sizes, state.pipeline));
    OPTIX_CHECK(optixUtilAccumulateStackSizes(state.rt_hit_group, &stack_sizes, state.pipeline));

    uint32_t max_trace_depth = 2;
    uint32_t max_cc_depth = 0;
    uint32_t max_dc_depth = 0;
    uint32_t direct_callable_stack_size_from_traversal;
    uint32_t direct_callable_stack_size_from_state;
    uint32_t continuation_stack_size;
    OPTIX_CHECK(optixUtilComputeStackSizes(
        &stack_sizes,
        max_trace_depth,
        max_cc_depth,
        max_dc_depth,
        &direct_callable_stack_size_from_traversal,
        &direct_callable_stack_size_from_state,
        &continuation_stack_size
    ));

    const uint32_t max_traversal_depth = 1;
    OPTIX_CHECK(optixPipelineSetStackSize(
        state.pipeline,
        direct_callable_stack_size_from_traversal,
        direct_callable_stack_size_from_state,
        continuation_stack_size,
        max_traversal_depth
    ));
}

void RayTracer::createSBT() {
    auto &state = this->optix;

    // RG
    RayGenRecord rg_sbt;
    OPTIX_CHECK(optixSbtRecordPackHeader(state.rt_raygen_group, &rg_sbt));

    CUdeviceptr d_raygen_record;
    const size_t raygen_record_size = sizeof(RayGenRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_raygen_record), raygen_record_size));
    CUDA_CHECK(
        cudaMemcpy(reinterpret_cast<void *>(d_raygen_record), &rg_sbt, raygen_record_size, cudaMemcpyHostToDevice)
    );

    // MS
    MissRecord miss_record;
    OPTIX_CHECK(optixSbtRecordPackHeader(state.rt_miss_group, &miss_record));

    CUdeviceptr d_miss_record;
    const size_t miss_record_size = sizeof(MissRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_miss_record), miss_record_size));
    CUDA_CHECK(
        cudaMemcpy(reinterpret_cast<void *>(d_miss_record), &miss_record, miss_record_size, cudaMemcpyHostToDevice)
    );

    // HG
    HitGroupRecord hitgroup_record;
    OPTIX_CHECK(optixSbtRecordPackHeader(state.rt_hit_group, &hitgroup_record));

    CUdeviceptr d_hitgroup_record;
    const size_t hitgroup_record_size = sizeof(HitGroupRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_hitgroup_record), hitgroup_record_size));
    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_hitgroup_record), &hitgroup_record, hitgroup_record_size, cudaMemcpyHostToDevice
    ));

    state.sbt.raygenRecord = d_raygen_record;
    state.sbt.missRecordBase = d_miss_record;
    state.sbt.missRecordStrideInBytes = static_cast<uint32_t>(miss_record_size);
    state.sbt.missRecordCount = 1;
    state.sbt.hitgroupRecordBase = d_hitgroup_record;
    state.sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>(hitgroup_record_size);
    state.sbt.hitgroupRecordCount = 1;

    CUDA_CHECK(cudaStreamCreate(&state.stream));
}

void RayTracer::initialize() {
    if (this->optix.context != nullptr) {
        return;
    }

    // Initialize CUDA
    CUDA_CHECK(cudaFree(0));

    OptixDeviceContext context;
    CUcontext cuCtx = 0; // zero means take the current context
    OPTIX_CHECK(optixInit());
    OptixDeviceContextOptions options = {};
#ifdef DEBUG
    options.logCallbackFunction = &context_log_cb;
    options.logCallbackLevel = 4;
    options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
#endif
    OPTIX_CHECK(optixDeviceContextCreate(cuCtx, &options, &context));
    this->optix.context = context;

    this->createModule();
    this->createProgramGroups();
    this->createPipeline();
    this->createSBT();
}

void RayTracer::destroy() {
    if (this->optix.context == nullptr) {
        return;
    }

    OPTIX_CHECK(optixDeviceContextDestroy(this->optix.context));
    this->optix.context = nullptr;
}

void RayTracer::setTriangles(torch::Tensor &vertices, torch::Tensor &indices) {
    auto &state = this->optix;
    this->clearGAS();

    uint32_t triangle_input_flags[1] = {
        OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING
    };

    const size_t vertices_size = sizeof(float3) * vertices.size(0);
    CUdeviceptr d_vertices = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_vertices), vertices_size));
    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_vertices),
        vertices.contiguous().data<float>(),
        vertices_size,
        cudaMemcpyDeviceToDevice
    ));

    const size_t indices_size = sizeof(int3) * indices.size(0);
    CUdeviceptr d_indices = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_indices), indices_size));
    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_indices), indices.contiguous().data<int>(), indices_size, cudaMemcpyDeviceToDevice
    ));

    OptixBuildInput triangle_input = {};
    triangle_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triangle_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangle_input.triangleArray.numVertices = static_cast<uint32_t>(vertices.size(0));
    triangle_input.triangleArray.vertexBuffers = &d_vertices;
    triangle_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    triangle_input.triangleArray.numIndexTriplets = static_cast<uint32_t>(indices.size(0));
    triangle_input.triangleArray.indexBuffer = d_indices;
    triangle_input.triangleArray.flags = triangle_input_flags;
    triangle_input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_NONE;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes gas_buffer_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(state.context, &accel_options, &triangle_input, 1, &gas_buffer_sizes));

    OptixTraversableHandle gas_handle;
    CUdeviceptr d_gas_output_buffer;
    CUdeviceptr d_temp_buffer;
    size_t temp_buffer_size = gas_buffer_sizes.tempSizeInBytes;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_gas_output_buffer), gas_buffer_sizes.outputSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_temp_buffer), temp_buffer_size));

    OPTIX_CHECK(optixAccelBuild(
        state.context,
        0,
        &accel_options,
        &triangle_input,
        1,
        d_temp_buffer,
        temp_buffer_size,
        d_gas_output_buffer,
        gas_buffer_sizes.outputSizeInBytes,
        &gas_handle,
        nullptr,
        0
    ));

    // We can now free the scratch space buffer used during build and the vertex
    // inputs, since they are not needed by our trivial shading method
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_temp_buffer)));
    CUDA_CHECK(cudaFree((void *)d_vertices));
    CUDA_CHECK(cudaFree((void *)d_indices));

    state.gas_handle = gas_handle;
    state.gas_output_buffer = d_gas_output_buffer;
}

void RayTracer::clearGAS() {
    auto &state = this->optix;
    if (state.gas_handle != 0) {
        state.gas_handle = 0;
    }
    if (state.gas_output_buffer != 0) {
        CUDA_CHECK(cudaFree((void *)state.gas_output_buffer));
        state.gas_output_buffer = 0;
    }
}

RayTraceResult RayTracer::trace(torch::Tensor &rays_o, torch::Tensor &rays_d, float tmin, float tmax) {
    RayTraceResult result;
    auto n_rays = rays_o.size(0);
    auto float_opts = rays_o.options().dtype(torch::kFloat32);
    auto int_opts = rays_o.options().dtype(torch::kInt32);
    auto bool_opts = rays_o.options().dtype(torch::kBool);
    result.triangles = torch::full({n_rays}, -1, int_opts);
    result.uvs = torch::full({n_rays, 2}, 0.0, float_opts);
    result.rays_t = torch::full({n_rays}, 0.0, float_opts);

    if (n_rays == 0) {
        return result;
    }

    auto &state = this->optix;
    RtParams params;
    params.rays_o = (float3 *)rays_o.contiguous().data<float>();
    params.rays_d = (float3 *)rays_d.contiguous().data<float>();
    params.tmin = tmin;
    params.tmax = tmax;
    params.handle = state.gas_handle;

    params.triangles = result.triangles.data_ptr<int>();
    params.uvs = result.uvs.data_ptr<float>();
    params.rays_t = result.rays_t.data_ptr<float>();

    RtParams *d_params;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_params), sizeof(RtParams)));
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void *>(d_params), &params, sizeof(RtParams), cudaMemcpyHostToDevice, state.stream
    ));
    OPTIX_CHECK(optixLaunch(
        state.pipeline,
        state.stream,
        reinterpret_cast<CUdeviceptr>(d_params),
        sizeof(RtParams),
        &state.sbt,
        n_rays,
        1,
        1
    ));
    CUDA_SYNC_CHECK();

    CUDA_CHECK(cudaFree(d_params));

    return result;
}

} // namespace optixrt
