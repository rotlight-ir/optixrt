from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from optixrt import optixrt_ext

renderer_file = Path(__file__).parent / "optixrt_ext_generated_tracer.cu.optixir"


@dataclass
class OptixRtSettings:
    tmin: float = 1e-4
    tmax: float = 1000


@dataclass
class RayTraceResult:
    triangles: Tensor
    uvs: Tensor
    rays_t: Tensor


class OptixRayTracer:
    def __init__(self, settings: OptixRtSettings):
        self.settings = settings
        self.triangles = torch.zeros(0, 3)
        self.tracer = optixrt_ext.RayTracer(str(renderer_file))
        self.tracer.initialize()

    def trace(self, rays_o: Tensor, rays_d: Tensor) -> RayTraceResult:
        result: RayTraceResult = self.tracer.trace(
            rays_o,
            rays_d,
            self.settings.tmin,
            self.settings.tmax,
        )

        return result

    def set_triangles(self, vertices: Tensor, indices: Tensor):
        self.tracer.set_triangles(vertices, indices)
