// Python interface to the public TCIM Runtime Lite C++ API used by this project.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tcim/tcim_runtime.h>

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace py = pybind11;
using namespace tcim;
using Weights = Module::WeightManager;
using Options = Module::Option;
using RunOptions = Module::RunOption;

namespace {
void check(Status status, const std::string& operation) {
    if (status != OK) {
        std::ostringstream msg;
        msg << operation << ": " << status << " (" << int(status) << ")";
        throw std::runtime_error(msg.str());
    }
}

template <class T>
T checked(T obj, const std::string& operation) {
    check(obj.GetInitStatus(), operation);
    return obj;
}

py::dtype dtype(const TensorInfo& info) {
    switch (info.DataType()) {
        case INT8: return py::dtype("int8");
        case UINT8: return py::dtype("uint8");
        case INT16: return py::dtype("int16");
        case UINT16: return py::dtype("uint16");
        case INT32: return py::dtype("int32");
        case UINT32: return py::dtype("uint32");
        case FLOAT16: return py::dtype("float16");
        case FLOAT32: return py::dtype("float32");
        default: throw py::value_error("Unsupported XH2 host tensor type");
    }
}

// Only a CPU tensor may back a NumPy view. The base object keeps its storage live.
py::array view(Tensor& t) {
    const auto& info = t.Info();
    if (t.Device() != CPU || info.Format() != ND || !t.Data())
        throw py::value_error("Expected a host ND tensor");
    return py::array(dtype(info), info.Shape(), info.Stride(), t.Data(),
                     py::cast(&t, py::return_value_policy::reference));
}

void input(Module& mod, const std::string& name, const py::array& a) {
    auto info = checked(mod.GetInputInfo(name), "input " + name);
    const auto& shape = info.Shape();
    if (a.ndim() != py::ssize_t(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error("Unexpected input shape for " + name);
    if (!a.dtype().equal(dtype(info)))
        throw py::value_error("Unexpected input dtype for " + name);
    auto cpu = checked(Tensor::CreateHostTensor(info), "allocate " + name);
    // A temporary view is restricted to the synchronous copy, including strided inputs.
    if (info.Format() != ND || !cpu.Data())
        throw py::value_error("Expected ND input " + name);
    py::array target(dtype(info), shape, info.Stride(), cpu.Data(), py::none());
    target.attr("__setitem__")(py::ellipsis(), a);
    check(mod.SetInput(name, cpu), "set_input " + name);
}

Tensor output(Module& mod, const std::string& name) {
    auto info = checked(mod.GetOutputInfo(name), "output " + name);
    auto cpu = checked(Tensor::CreateHostTensor(info), "allocate " + name);
    check(mod.GetOutput(name, cpu), "get_output " + name);
    return cpu;
}

void transfer(Buffer& buffer, py::array& a, size_t offset, bool to_host) {
    const size_t size = a.nbytes();
    const char kind = a.dtype().kind();
    if (!(a.flags() & py::array::c_style) || !size ||
        (kind != 'f' && kind != 'u' && kind != 'i'))
        throw py::value_error("Expected a nonempty contiguous numeric buffer");
    if (offset > buffer.Size() || size > buffer.Size() - offset)
        throw py::value_error("Copy exceeds device buffer");
    if (to_host)
        check(buffer.CopyToHost(a.mutable_data(), size, offset), "copy_to_host");
    else
        check(buffer.CopyFromHost(a.data(), size, offset), "copy_from_host");
}

struct LoadOptions {
    Options options;
    size_t offset = 0, size = 0;
    explicit LoadOptions(Weights& w) : options(w) {}
    explicit LoadOptions(int device) : options(device) {}
};

Module load(const std::string& path, const LoadOptions& o) {
    auto size = std::filesystem::file_size(path);
    if (!size || o.offset > size || o.size > size - o.offset)
        throw std::invalid_argument("Invalid model extent");
    return checked(Module::LoadFromFile(path, o.options), "load " + path);
}
}  // namespace

PYBIND11_MODULE(_m50_native, m) {
    m.def("get_device_num", &GetDeviceNum, py::arg("backend") = "Xh2HalBackend");
    m.def("get_version", &GetVersion);
    py::class_<DevManager>(m, "DevManager")
        .def(py::init([](const std::vector<int>& ids, const std::string& backend) {
            auto count = GetDeviceNum(backend);
            if (ids.size() != 1 || ids[0] < 0 || ids[0] >= count)
                throw py::value_error("Expected one available XH2 device per engine");
            return checked(DevManager::Create(ids, backend), "DevManager");
        }), py::arg("ids"), py::arg("backend") = "Xh2HalBackend");
    py::class_<Weights>(m, "WeightManager")
        .def(py::init([](const DevManager& d) {
            return checked(Weights::CreateWeightManager(d), "WeightManager");
        }), py::keep_alive<1, 2>());
    py::class_<LoadOptions>(m, "Option")
        .def(py::init<Weights&>(), py::keep_alive<1, 2>())
        .def(py::init([](int device) {
            if (device < 0 || device >= GetDeviceNum("Xh2HalBackend"))
                throw py::value_error("Unavailable XH2 device");
            return LoadOptions(device);
        }), py::arg("device") = 0)
        .def("set_model_offset", [](LoadOptions& o, size_t offset, size_t size) {
            if (!size) throw py::value_error("Empty model extent");
            o.offset = offset;
            o.size = size;
            o.options.SetModelOffset(offset, size);
        })
        .def("set_dummy_tensors", [](LoadOptions& o, std::vector<std::string> names) {
            o.options.SetDummyTensors(names);
        })
        .def("enable_host_lazy_loading", [](LoadOptions& o, bool lazy) {
            o.options.EnableHostLazyLoading(lazy);
        });
    py::class_<Stream>(m, "Stream")
        // XH2 initializes a stream on SetStream, not on construction.
        .def(py::init<bool>(), py::arg("auto_yield") = true)
        .def("sync", [](Stream& s) { check(s.Sync(), "stream sync"); },
             py::call_guard<py::gil_scoped_release>());
    py::class_<RunOptions>(m, "RunOption")
        .def(py::init([](int64_t rounds) {
            if (rounds <= 0) throw py::value_error("Invalid run count");
            RunOptions opts;
            opts.Rounds(rounds);
            return opts;
        }), py::arg("rounds") = 1);
    py::class_<TensorInfo>(m, "TensorInfo")
        .def_property_readonly("shape", &TensorInfo::Shape)
        .def_property_readonly("stride", &TensorInfo::Stride)
        .def_property_readonly("mem_size", &TensorInfo::MemSize)
        .def_property_readonly("dtype", [](const TensorInfo& i) {
            return dtype(i).attr("type");
        })
        .def("is_contiguous", &TensorInfo::IsContiguous);
    py::class_<Buffer>(m, "Buffer")
        .def_static("allocate", [](size_t size, int device) {
            if (!size || device < 0 || device >= GetDeviceNum("Xh2HalBackend"))
                throw py::value_error("Invalid device buffer request");
            return checked(Buffer::CreateDeviceBuffer(size, device, "Xh2HalBackend"),
                           "allocate KV arena");
        }, py::call_guard<py::gil_scoped_release>())
        .def("tensor", [](Buffer& b, const TensorInfo& info, size_t offset, size_t size) {
            if (b.Device() == CPU || !size || size < info.MemSize() ||
                offset > b.Size() || size > b.Size() - offset)
                throw py::value_error("Invalid device tensor extent");
            auto part = checked(b.GetSubBuffer(size, offset), "KV sub-buffer");
            return checked(Tensor(info, part), "KV tensor");
        }, py::keep_alive<0, 1>())
        .def("copy_to_host", [](Buffer& b, py::array a, size_t offset) {
            transfer(b, a, offset, true);
        }, py::arg("data").noconvert(), py::arg("offset") = 0)
        .def("copy_from_host", [](Buffer& b, py::array a, size_t offset) {
            transfer(b, a, offset, false);
        }, py::arg("data").noconvert(), py::arg("offset") = 0);
    py::class_<Tensor>(m, "Tensor")
        .def_property_readonly("info", &Tensor::Info, py::return_value_policy::reference_internal)
        .def("buffer", &Tensor::Buffer, py::return_value_policy::reference_internal)
        .def("numpy", &view)
        .def("set_zero", [](Tensor& t) { check(t.SetZero(), "set_zero"); })
        .def("copy_to", [](Tensor& t, Tensor& dst) { check(t.CopyTo(dst), "copy_to"); })
        .def("clone", [](Tensor& t) { return checked(t.Clone(), "clone"); });
    py::class_<Module>(m, "Module")
        .def("get_backend_name", &Module::GetBackendName)
        .def("get_core_num", &Module::GetCoreNum)
        .def("get_num_inputs", &Module::GetInputNum)
        .def("get_num_outputs", &Module::GetOutputNum)
        .def("get_input_name", &Module::GetInputName)
        .def("get_output_name", &Module::GetOutputName)
        .def("get_input_info", [](Module& g, const std::string& name) {
            return checked(g.GetInputInfo(name), "input " + name);
        })
        .def("get_output_info", [](Module& g, const std::string& name) {
            return checked(g.GetOutputInfo(name), "output " + name);
        })
        .def("set_input", &input, py::arg("name"), py::arg("data").noconvert())
        .def("get_output", &output)
        .def("get_dev_input", [](Module& g, const std::string& name) {
            return checked(g.GetDevInput(name), "device input " + name);
        }, py::keep_alive<0, 1>())
        .def("get_dev_output", [](Module& g, const std::string& name) {
            return checked(g.GetDevOutput(name), "device output " + name);
        }, py::keep_alive<0, 1>())
        .def("set_dev_input", [](Module& g, const std::string& name, Tensor& t) {
            check(g.SetDevInput(name, t), "bind input " + name);
        })
        // A sub-buffer borrows its parent. Retain the whole chain for both modules.
        .def("bind_cache", [](Module& g, const std::string& name, Tensor& t) {
            check(g.SetDevInput(name, t), "bind KV " + name);
        }, py::keep_alive<1, 3>())
        .def("set_dev_output", [](Module& g, const std::string& name, Tensor& t) {
            check(g.SetDevOutput(name, t), "bind output " + name);
        })
        .def("set_stream", [](Module& g, Stream& stream) {
            check(g.SetStream(stream), "set_stream");
        }, py::keep_alive<1, 2>())
        .def("run", [](Module& g, bool sync, const RunOptions& opts) {
            check(g.Run(sync, opts), "run");
        }, py::arg("sync") = false, py::arg("run_option") = RunOptions(),
           py::call_guard<py::gil_scoped_release>())
        .def("sync", [](Module& g) { check(g.Sync(), "sync"); },
             py::call_guard<py::gil_scoped_release>());
    m.def("load", &load, py::keep_alive<0, 2>(), py::call_guard<py::gil_scoped_release>());
#ifdef M50_WORKSPACE_PROBE
    // TCIM 1.5.0 labels GetWorkspaces internal. Diagnostic builds only.
    // Observe idle modules without exposing pointers or mutable buffers.
    m.def("workspace_snapshot", [](Module& first, Module& second) {
        const auto& a = first.GetWorkspaces();
        const auto& b = second.GetWorkspaces();
        auto describe = [](const std::vector<Buffer>& buffers) {
            py::list rows;
            for (const auto& buffer : buffers) {
                check(buffer.GetInitStatus(), "workspace");
                py::dict row;
                row["size"] = buffer.Size();
                row["device"] = buffer.DeviceId();
                row["has_data"] = buffer.Data() != nullptr;
                rows.append(row);
            }
            return rows;
        };
        py::dict result;
        result["prefill"] = describe(a);
        result["decoder"] = describe(b);
        if (a.size() == 1 && b.size() == 1 && a[0].Data() && b[0].Data())
            result["same_base"] = a[0].DeviceId() == b[0].DeviceId() &&
                                  a[0].Data() == b[0].Data();
        return result;
    });
#endif
}
