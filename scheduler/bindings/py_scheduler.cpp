// Python bindings: exposes inferno::Scheduler as engine._sched.Scheduler with
// the same interface as engine.batcher.PyScheduler.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inferno/scheduler.hpp"

namespace py = pybind11;
using inferno::Plan;
using inferno::Scheduler;

PYBIND11_MODULE(_sched, m) {
  m.doc() = "Native admission / batch-forming scheduler";

  py::class_<Plan>(m, "Plan")
      .def_readonly("admit", &Plan::admit)
      .def_readonly("evict", &Plan::evict)
      .def_readonly("dropped", &Plan::dropped);

  py::class_<Scheduler>(m, "Scheduler")
      .def(py::init<int, int, int, std::int64_t>(), py::arg("max_slots"), py::arg("max_queue") = 1024,
           py::arg("max_prefill_tokens") = 2048, py::arg("aging_ms") = 1000)
      .def("submit", &Scheduler::submit, py::arg("request_id"), py::arg("prompt_len"),
           py::arg("priority"), py::arg("now_ms"))
      // cancel() may spin until the engine thread drains the inbox, and that
      // thread needs the GIL to make progress: release it here.
      .def("cancel", &Scheduler::cancel, py::call_guard<py::gil_scoped_release>())
      .def("queue_depth", &Scheduler::queue_depth)
      .def("plan", &Scheduler::plan)
      .def("finish", &Scheduler::finish)
      .def("active_count", &Scheduler::active_count)
      .def("free_slots", &Scheduler::free_slots);
}
