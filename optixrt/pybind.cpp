#include "optixrt.h"
#include <torch/extension.h>
#include <tuple>

PYBIND11_MODULE(optixrt_ext, m) {
    py::class_<optixrt::RayTraceResult>(m, "RayTraceResult")
        .def(py::init())
        .def_readwrite("triangles", &optixrt::RayTraceResult::triangles)
        .def_readwrite("uvs", &optixrt::RayTraceResult::uvs)
        .def_readwrite("rays_t", &optixrt::RayTraceResult::rays_t);

    py::class_<optixrt::RayTracer>(m, "RayTracer")
        .def(py::init<const std::string &>())
        .def("initialize", &optixrt::RayTracer::initialize)
        .def("destroy", &optixrt::RayTracer::destroy)
        .def("trace", &optixrt::RayTracer::trace)
        .def("set_triangles", &optixrt::RayTracer::setTriangles);
}
