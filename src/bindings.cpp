#include "sampling_maps/core.hpp"
#include "sampling_maps/index.hpp"
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <utility>
namespace py = pybind11;
using namespace lsm;
struct Points {
    std::vector<U> ids;
};
using Wire = std::array<U, 6>;
static Box box(const Wire& w) {
    return {{w[0], w[2], w[4]}, {w[1], w[3], w[5]}};
}
static Wire wire(const Box& b) {
    return {b.lo[0], b.hi[0], b.lo[1], b.hi[1], b.lo[2], b.hi[2]};
}

PYBIND11_MODULE(_core, m) {
    py::register_exception<BudgetExceeded>(m, "BudgetExceeded");
    m.def("merge_boxes", [](const std::vector<Wire>& rows) {
        RegionSet a;
        for (const auto& row : rows)
            a.push_back(box(row));
        coalesce(a);
        std::vector<Wire> result;
        for (const auto& b : a)
            result.push_back(wire(b));
        return result;
    });
    py::class_<Points>(m, "GridPoints", py::buffer_protocol())
        .def(py::init<>())
        .def("__len__", [](const Points& p) { return p.ids.size(); })
        .def_buffer([](Points& p) {
            return py::buffer_info(p.ids.data(), sizeof(U), py::format_descriptor<U>::format(), 1,
                                   {p.ids.size()}, {sizeof(U)}, true);
        });
    py::class_<GridControl>(m, "GridControl")
        .def(py::init<ParameterDomain>())
        .def("reuse",
             [](const GridControl& c, const std::vector<float>& z, double u, py::object obj) {
                 const auto& input = obj.cast<const Points&>();
                 std::vector<std::vector<U>> groups;
                 int uniform = -1;
                 {
                     py::gil_scoped_release release;
                     groups = c.group({z, u}, input.ids, &uniform);
                 }
                 py::dict out;
                 if (uniform >= 0)
                     out[py::int_(uniform)] = obj;
                 else
                     for (U j = 0; j < groups.size(); j++)
                         if (!groups[j].empty()) {
                             out[py::int_(j)] = py::cast(Points{std::move(groups[j])});
                         }
                 return out;
             })
        .def("group",
             [](const GridControl& c, const std::vector<float>& z, double u, py::bytes points) {
                 char* p = nullptr;
                 Py_ssize_t n = 0;
                 if (PyBytes_AsStringAndSize(points.ptr(), &p, &n) != 0)
                     throw py::error_already_set();
                 check(n % sizeof(U) == 0, "invalid grid point buffer");
                 std::vector<U> ids(n / sizeof(U));
                 if (n)
                     std::memcpy(ids.data(), p, n);
                 std::vector<std::vector<U>> groups;
                 {
                     py::gil_scoped_release release;
                     groups = c.group({z, u}, ids);
                 }
                 py::dict out;
                 for (U j = 0; j < groups.size(); j++)
                     if (!groups[j].empty()) {
                         const auto& ids = groups[j];
                         out[py::int_(j)] = py::bytes(reinterpret_cast<const char*>(ids.data()),
                                                      ids.size() * sizeof(U));
                     }
                 return out;
             });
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
        .def(py::init<ParameterDomain, Wide, Wide, bool, bool, U>(), py::arg("domain"),
             py::arg("visits") = 8000000, py::arg("fragments") = 1000000, py::arg("joint") = true,
             py::arg("tight") = true, py::arg("enumeration_limit") = 64,
             py::call_guard<py::gil_scoped_release>())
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
    m.def("calibrate_tail", []() {
        const TailCalibration* c;
        {
            py::gil_scoped_release release;
            NumericEnvironment::validate();
            c = &NumericEnvironment::exponential_tail();
        }
        py::dict out;
        out["count"] = c->checked;
        out["maximum_bits"] = c->max_bits;
        out["seconds"] = c->seconds;
        return out;
    });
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
