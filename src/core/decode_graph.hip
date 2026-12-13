#include "decode_graph.h"

#include "runtime_hip_error.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

void log_hip_error(const char* op, hipError_t error) noexcept {
    if (error != hipSuccess) {
        std::fprintf(stderr, "HIP cleanup failed during %s: %s\n", op, hipGetErrorString(error));
    }
}

void destroy_graph_exec(hipGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_hip_error("hipGraphExecDestroy", hipGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(hipGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_hip_error("hipGraphDestroy", hipGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(hipStream_t stream) noexcept {
    hipGraph_t discard = nullptr;
    log_hip_error("hipStreamEndCapture(discard)", hipStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}


} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_), storage_(std::move(other.storage_)) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this != &other) {
        reset();
        graph_       = other.graph_;
        storage_     = std::move(other.storage_);
        other.graph_ = nullptr;
    }
    return *this;
}

void DecodeGraphDefinition::capture(hipStream_t stream, const std::function<void()>& body) {
    reset();
    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
              "begin HIP graph capture");

    try {
        body();
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    hipGraph_t graph       = nullptr;
    const hipError_t error = hipStreamEndCapture(stream, &graph);
    if (error != hipSuccess) {
        destroy_graph(graph);
        check_hip(error, "end HIP graph capture");
    }
    graph_ = graph;
}

void DecodeGraphDefinition::rewrite(
    const std::function<std::vector<std::shared_ptr<DeviceArena>>(hipGraph_t)>& rewriter) {
    if (!ready()) { throw std::logic_error("cannot rewrite an empty HIP Graph definition"); }
    storage_ = rewriter(graph_);
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    destroy_graph(graph_);
    storage_.clear();
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this != &other) {
        reset();
        exec_       = other.exec_;
        other.exec_ = nullptr;
    }
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty HIP Graph definition");
    }
    reset();

    hipGraphNode_t error_node = nullptr;
    char log[1024]{};
    const hipError_t error =
        hipGraphInstantiate(&exec_, definition.graph_, &error_node, log, sizeof(log));
    if (error != hipSuccess) {
        destroy_graph_exec(exec_);
        (void)hipGetLastError();
        throw RuntimeHipError(error, std::string("instantiate HIP graph: ") + log);
    }
}

void DecodeGraphExecutable::upload(hipStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot upload an empty HIP Graph executable"); }
    check_hip(hipGraphUpload(exec_, stream), "upload HIP graph");
}

void DecodeGraphExecutable::launch(hipStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot launch an empty HIP Graph executable"); }
    check_hip(hipGraphLaunch(exec_, stream), "launch HIP graph");
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

} // namespace ninfer
