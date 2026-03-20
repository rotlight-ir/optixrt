#include <optix.h>
#include "rt.h"
#define MISS_FLAG (1u<<30)

extern "C" {
__constant__ RtParams params;
}


extern "C" __global__ void __raygen__rt() {
    const uint3 launch_index = optixGetLaunchIndex();
    const unsigned int pixel_idx = launch_index.x;

    unsigned int primitive_idx_uint;
    unsigned int hit_u_uint;
    unsigned int hit_v_uint;
    unsigned int tmax_uint;

    optixTrace(
        params.handle,
        params.rays_o[pixel_idx],
        params.rays_d[pixel_idx],
        params.tmin,
        params.tmax,
        0.0f,                     // rayTime -- used for motion blur
        OptixVisibilityMask(255), // Specify always visible
        OPTIX_RAY_FLAG_NONE,
        0, // SBT offset
        1, // SBT stride
        0, // missSBTIndex
        primitive_idx_uint,
        hit_u_uint,
        hit_v_uint,
        tmax_uint
    );

    if (primitive_idx_uint != MISS_FLAG) {
        params.triangles[pixel_idx] = (int) primitive_idx_uint;
        params.uvs[pixel_idx * 2] = __uint_as_float(hit_u_uint);
        params.uvs[pixel_idx * 2 + 1] = __uint_as_float(hit_v_uint);
        params.rays_t[pixel_idx] = __uint_as_float(tmax_uint);
    }
}

// --------
// Miss
// --------

extern "C" __global__ void __miss__rt() { optixSetPayload_0(MISS_FLAG); }

// --------
// Closest Hit
// --------

extern "C" __global__ void __closesthit__rt() {
    float2 uv = optixGetTriangleBarycentrics();

    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(uv.x));
    optixSetPayload_2(__float_as_uint(uv.y));
    optixSetPayload_3(__float_as_uint(optixGetRayTmax()));
}
