#pragma once
#include <optix.h>
#include <vector_types.h>

struct RtParams {
    int *triangles;
    float *uvs;
    float *rays_t;

    float3 *rays_o;
    float3 *rays_d;

    float tmin;
    float tmax;

    OptixTraversableHandle handle;
};

struct RayGenData {};

struct MissData {};

struct HitGroupData {};
