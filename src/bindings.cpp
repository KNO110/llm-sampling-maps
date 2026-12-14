#include "sampling_maps/core.hpp"
#include "sampling_maps/index.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <utility>
namespace py = pybind11;
using namespace lsm;
using Wire = std::array<U, 6>;
static Box box(const Wire& w) {
    return {{w[0], w[2], w[4]}, {w[1], w[3], w[5]}};
}
static Wire wire(const Box& b) {
    return {b.lo[0], b.hi[0], b.lo[1], b.hi[1], b.lo[2], b.hi[2]};
}

PYBIND11_MODULE(_core, m) {
    py::register_exception<BudgetExceeded>(m, "BudgetExceeded");
    py::class_<RegionIndex>(m, "RegionIndex")
        .def(py::init([](const Wire& domain, const std::vector<Wire>& rows) {
            RegionSet regions;
            for (auto& w : rows)
                regions.push_back(box(w));
            py::gil_scoped_release release;
            return RegionIndex(box(domain), std::move(regions));
        }))
        .def("lookup", &RegionIndex::lookup)
        .def("intersect",
             [](const RegionIndex& idx, const Wire& w) { return idx.intersect(box(w)); });
    py::class_<Axis>(m, "Axis")
        .def(py::init<float, float>())
        .def(py::init<const std::vector<float>&>())
        .def("index", &Axis::index)
        .def("at", [](const Axis& a, U i) { return value(a.at(i)); })
        .def_readonly("size", &Axis::size);
    py::class_<ParameterDomain>(m, "ParameterDomain")
        .def(py::init<Axis, Axis, Axis>())
        .def("index", &ParameterDomain::index)
        .def("values", &ParameterDomain::values)
        .def("full", [](const ParameterDomain& d) { return wire(d.full()); })
        .def("count", [](const ParameterDomain& d) { return d.full().volume().decimal(); });
    py::class_<IntervalSolver>(m, "IntervalSolver")
        .def(py::init<ParameterDomain, Wide, Wide, bool, bool>(), py::arg("domain"),
             py::arg("visits") = 8000000, py::arg("fragments") = 1000000, py::arg("joint") = true,
             py::arg("tight") = true, py::call_guard<py::gil_scoped_release>())
        .def("split", [](const IntervalSolver& solver, const std::vector<float>& scores, double u,
                         const std::vector<Wire>& input) {
            Partition part;
            {
                py::gil_scoped_release release;
                RegionSet pop;
                for (auto& w : input)
                    pop.push_back(box(w));
                part = solver.split({scores, u}, pop);
            }
            py::dict output, stats;
            for (auto& b : part.buckets) {
                std::vector<Wire> ranges;
                for (auto& r : b.regions)
                    ranges.push_back(wire(r));
                output[py::int_(b.rank)] = py::cast(ranges);
            }
            stats["visits"] = part.stats.visits;
            stats["singleton"] = part.stats.singleton;
            stats["decisions"] = part.stats.decisions;
            stats["weights"] = part.stats.weights;
            stats["fragments"] = part.stats.fragments;
            return py::make_tuple(output, stats);
        });
    m.def("select", [](const std::vector<float>& scores, double u, float t, float p, float min_p) {
        return SamplerPolicy::select({scores, u}, t, p, min_p);
    });
    m.def("draws", &SamplerPolicy::draws, py::arg("seed"), py::arg("count"),
          py::arg("profile") = "native");
    m.def("native_profile", &SamplerPolicy::native_profile);
    m.def("validate", &NumericEnvironment::validate);
    m.def("calibrate", [](bool log) {
        const Calibration* c;
        {
            py::gil_scoped_release release;
            NumericEnvironment::validate();
            c = log ? &NumericEnvironment::logarithm() : &NumericEnvironment::exponential();
        }
        py::dict out;
        out["count"] = c->checked;
        out["fingerprint"] = std::to_string(c->fingerprint);
        out["max_drop"] = c->exp_drop;
        out["log_breaks"] = c->log_breaks.size();
        out["seconds"] = c->seconds;
        return out;
    });
}
