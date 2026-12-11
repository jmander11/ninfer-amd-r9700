#include "core/device.h"
#include "ninfer/ops/sampling.h"
#include "targets/qwen4/impl/runtime/program.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <ninfer/targets/qwen3/prepared_prompt.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {
// Only the qualification owner thread submits runtime H2D copies on this stream.
thread_local std::size_t fail_h2d_bytes = 0;
}

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                           hipMemcpyKind kind, hipStream_t stream) {
    if (kind == hipMemcpyHostToDevice && fail_h2d_bytes != 0 &&
        (fail_h2d_bytes == bytes || fail_h2d_bytes == SIZE_MAX)) {
        fail_h2d_bytes = 0;
        return hipErrorInvalidValue; // this call queued no work
    }
    return __real_hipMemcpyAsync(dst, src, bytes, kind, stream);
}

namespace ninfer::targets::qwen4 {
class ProgramParityAccess {
public:
    static DecodeResult decode(Program& p, std::span<const DecodeRow> rows, DecodeExecution route,
                               DecodeTrace* trace = nullptr, int bad_row = -1) {
        return p.forward_.decode(rows, route, trace, bad_row);
    }
    static auto ple_counters(const Program& p) {
        const auto& s = p.table_.store();
        return std::array{s.row_accesses(), s.cached_row_accesses(), s.resident_row_accesses(),
                          s.pages_read()};
    }
    static void read_state(Program& program, int lane, PinnedHostBuffer& dst) {
        auto& s = program.state_;
        const auto frontier = s.position(lane);
        if (frontier < 1 || frontier > 2 * kPagedKVPageSize) throw std::logic_error("bad fixture position");
        auto* out = static_cast<std::byte*>(dst.data());
        const auto copy = [&](const Tensor& x) {
            HIP_CHECK(hipMemcpyAsync(out, x.data, x.bytes(), hipMemcpyDeviceToHost, s.stream_));
            out += x.bytes();
        };
        for (int l = 0; l < kGdnLayers; ++l) {
            copy(s.gdn_.conv_slot(l, lane));
            copy(s.gdn_.recurrent_slot(l, lane));
        }
        copy(s.ple_history_.slice(2, lane, 1));
        copy(s.tail(lane));
        const auto pages = pages_for_tokens(frontier);
        std::memset(out + pages * page_bytes, 0, (2 - pages) * page_bytes);
        for (unsigned i = 0; i < pages; ++i)
            s.active(lane).pack_mapped_page_to_host(i, {out + i * page_bytes, page_bytes});
        HIP_CHECK(hipStreamSynchronize(s.stream_));
        const unsigned committed = frontier % kPagedKVPageSize;
        if (!committed) return;
        out += (pages - 1) * page_bytes;
        LayoutBuilder builder;
        const auto layout = plan_qsa_cache(builder, KvCacheFormat::Nvfp4, kPagedKVPageSize, 1, 1);
        unsigned index = 0;
        for (const auto& plane : layout.storage.planes) {
            const auto& p = plane.spec;
            const auto elem = dtype_size(p.dtype);
            const auto row = elem * p.leading_extent;
            const unsigned count = index >= 4 * kQsaLayers && (index - 4 * kQsaLayers) % 3 == 2
                ? committed / ops::kQsaBlockTokens * ops::kQsaBlockTokens : committed;
            for (int h = 0; h < p.head_extent; ++h) {
                if (p.intra_page_order == PagedKVIntraPageOrder::TokenFastest) {
                    for (int f = 0; f < p.leading_extent; ++f) {
                        std::memset(out + count * elem, 0, (kPagedKVPageSize - count) * elem);
                        out += kPagedKVPageSize * elem;
                    }
                } else {
                    std::memset(out + count * row, 0, (kPagedKVPageSize - count) * row);
                    out += kPagedKVPageSize * row;
                }
            }
            ++index;
        }
    }
    static constexpr std::size_t page_bytes = 9720 * kPagedKVPageSize;
    static constexpr std::size_t bytes = kGdnLayers *
        (kGdnConvChannels * (kGdnConvKernel - 1) * sizeof(std::uint16_t) +
         kGdnHeadDim * kGdnHeadDim * kGdnValueHeads * sizeof(float)) +
        (ops::kPleHistory * kPleChannels + kTokenDomain) * sizeof(std::uint16_t) + 2 * page_bytes;
};
} // namespace ninfer::targets::qwen4

namespace {
namespace q = ninfer::targets::qwen4;
namespace q3 = ninfer::targets::qwen3;
namespace leaf = ninfer::targets::qwen4_35b_a3b;
namespace fs = std::filesystem;
using ninfer::Tensor;
using Ids = std::span<const std::int32_t>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<std::int32_t> load_ids(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    require(bytes % 4 == 0 && bytes > 0 && bytes <= 4 * q::kMaxContext, "invalid I32 panel size");
    std::vector<std::int32_t> ids(bytes / 4);
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.read(reinterpret_cast<char*>(ids.data()), bytes);
    return ids;
}

class Dump {
public:
    explicit Dump(const fs::path& path)
        : stage_(q::kVocabRows * q::kScoreLogitColumns * sizeof(std::uint16_t)),
          file_(path, std::ios::binary) {
        file_.exceptions(std::ios::badbit | std::ios::failbit);
    }
    void append(const Tensor& logits, hipStream_t stream) {
        require(logits.bytes() <= stage_.size(), "logits exceed readback frame");
        HIP_CHECK(hipMemcpyAsync(stage_.data(), logits.data, logits.bytes(), hipMemcpyDeviceToHost,
                                 stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        file_.write(static_cast<const char*>(stage_.data()), logits.bytes());
    }
private:
    ninfer::PinnedHostBuffer stage_;
    std::ofstream file_;
};

void report(q::Program& program, ninfer::DeviceContext& device) {
    const auto& m = program.memory();
    std::cout << "sizing total_vram=" << device.total_vram() << " context=" << m.context_tokens
              << " pages=" << m.pages << " resolved_tokens=" << m.pages * ninfer::kPagedKVPageSize
              << " full_context_lanes=" << m.full_context_lanes << " headroom=" << m.headroom_bytes
              << " driver_allowance=" << m.startup.driver_allowance_bytes
              << " sampler=" << m.startup.sampler_bytes
              << " dflash_state=" << m.startup.dflash_state_bytes
              << " dflash_workspace=" << m.startup.dflash_workspace_bytes
              << " dflash_graphs=" << m.startup.dflash_graph_bytes
              << " ram_registration=" << m.startup.ram_registration_bytes
              << " disk_staging=" << m.startup.disk_staging_bytes
              << " tier_host=" << m.startup.tier_host_bytes
              << " runtime_reservation=" << m.startup.device_reservation_bytes()
              << " first_over_pages=" << m.first_over_pages
              << " state_bytes=" << m.state_bytes << " forward_bytes=" << m.forward_bytes
              << " pool_bytes=" << m.pool_bytes << " free_before_graphs=" << m.free_before_graphs
              << " free_after_graphs=" << m.free_after_graphs << " free_at_ready=" << m.free_at_ready
              << " resident_expert_bytes=" << m.resident_expert_bytes
              << " host_expert_bytes=" << m.host_expert_bytes << '\n' << std::flush;
}

void check_rows(const q::DecodeResult& result, std::size_t count) {
    require(std::ranges::all_of(std::span(result.healthy).first(count), std::identity{}),
            "QSA append retired a lane");
}

void teacher(q::Program& program, hipStream_t stream, Ids ids, const fs::path& out) {
    require(ids.size() >= 96, "teacher panel needs 96 IDs");
    ids = ids.first(96);
    fs::create_directories(out);
    {
        Dump logits(out / "prefill.bf16");
        const q::PrefillTrace trace{.logits = [&](const Tensor& x, int, hipStream_t s) {
            logits.append(x, s);
        }};
        auto score = std::vector<std::int32_t>(ids.begin(), ids.end());
        score.push_back(0);
        program.open(0, ids.size());
        static_cast<void>(program.score(0, score, &trace));
        program.close(0);
    }
    Dump decode(out / "decode.bf16");
    Dump eager(out / "eager.bf16");
    constexpr int prefix = 56;
    for (const bool graph : {true, false}) {
        program.open(0, ids.size());
        static_cast<void>(program.prefill_chunk(0, ids.first(prefix)));
        for (int i = prefix; i < static_cast<int>(ids.size()); ++i) {
            const q::DecodeRow row{0, ids[i]};
            const auto result = graph ? program.decode({&row, 1}) :
                                        program.decode_eager_diagnostic({&row, 1});
            check_rows(result, 1);
            require(program.position(0) == i + 1, "unexpected C1 frontier");
            (graph ? decode : eager).append(result.logits, stream);
        }
        program.close(0);
    }
}

void compact(q::Program& program, hipStream_t stream, Ids ids, const fs::path& out) {
    constexpr int steps = 8;
    require(ids.size() >= 480, "compact panels need at least 480 IDs");
    fs::create_directories(out);
    for (const int b : {4, 12}) {
        for (const bool different : {false, true}) {
            const auto name = "b" + std::to_string(b) + (different ? "-different" : "-identical");
            Dump single(out / (name + "-single.bf16"));
            Dump graph(out / (name + "-graph.bf16"));
            Dump eager(out / (name + "-eager.bf16"));
            std::vector<int> lanes(b);
            for (int i = 0; i < b; ++i) lanes[i] = (11 + 5 * i) % 12;
            const auto prompt = [&](int lane) {
                return ids.subspan(different ? 31 * lane : 0, 60 + (different ? lane : 0));
            };
            const auto token = [&](int lane, int step) {
                const auto p = prompt(lane);
                return p.data()[p.size() + step]; // validated source span contains every suffix
            };
            const auto open = [&](int lane) {
                const auto p = prompt(lane);
                program.open(lane, static_cast<int>(p.size()) + steps);
                static_cast<void>(program.prefill_chunk(lane, p));
            };
            // Single-lane graph baseline, step-major; each row has its own history.
            for (const int lane : lanes) open(lane);
            for (int j = 0; j < steps; ++j) {
                for (const int lane : lanes) {
                    const q::DecodeRow row{lane, token(lane, j)};
                    const auto result = program.decode({&row, 1});
                    check_rows(result, 1);
                    single.append(result.logits, stream);
                }
            }
            for (const int lane : lanes) program.close(lane);
            for (const bool replay : {true, false}) {
                for (const int lane : lanes) open(lane);
                for (int j = 0; j < steps; ++j) {
                    std::vector<q::DecodeRow> rows;
                    // Change compact row-to-lane mapping without changing graph topology.
                    for (int r = 0; r < b; ++r) {
                        const auto lane = lanes[(r + j) % b];
                        rows.push_back({lane, token(lane, j)});
                    }
                    const auto result = replay ? program.decode(rows) :
                                                 program.decode_eager_diagnostic(rows);
                    check_rows(result, rows.size());
                    for (int i = 0; i < b; ++i) {
                        const int lane = lanes[i];
                        require(program.position(lane) == static_cast<int>(prompt(lane).size()) + j + 1,
                                "compact publication applied to the wrong lane");
                        (replay ? graph : eager).append(result.logits.slice(1, (i + b - j % b) % b, 1),
                                                        stream);
                    }
                }
                for (const int lane : lanes) program.close(lane);
            }
        }
    }
}

void interleaved(q::Program& p, hipStream_t stream, Ids ids) {
    using Access = q::ProgramParityAccess;
    constexpr std::array graph{11, 2, 7, 4}, eager{0, 1, 3, 5};
    std::array cursor{63, 64, 62, 61};
    std::array offset{0, 80, 160, 240};
    const auto open = [&](int i) {
        for (int lane : {graph[i], eager[i]}) {
            p.open(lane, 80);
            static_cast<void>(p.prefill_chunk(lane, ids.subspan(offset[i], cursor[i])));
        }
    };
    for (int i = 0; i < 4; ++i) open(i);
    ninfer::PinnedHostBuffer lhs(Access::bytes), rhs(Access::bytes);
    ninfer::PinnedHostBuffer tail_a(2 * q::kTokenDomain), tail_b(tail_a.size());
    const auto same_state = [&](int a, int b, int position) {
        require(p.position(a) == position && p.position(b) == position, "interleaved frontier mismatch");
        Access::read_state(p, a, lhs);
        Access::read_state(p, b, rhs);
        require(std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0,
                "interleaved GDN/PLE/committed QSA/tail mismatch");
    };
    const auto retryable = [&](std::size_t fail_bytes, std::string_view diagnostic, auto&& submit) {
        fail_h2d_bytes = fail_bytes;
        bool rejected = false;
        try {
            submit();
        } catch (const std::runtime_error& e) {
            rejected = std::string_view(e.what()).starts_with(diagnostic);
        }
        const auto injected = fail_h2d_bytes == 0;
        fail_h2d_bytes = 0;
        require(injected && rejected, "expected injected H2D submission error");
    };
    retryable(SIZE_MAX, "upload staged embedding", [&] {
        static_cast<void>(p.prefill_chunk(graph[3], ids.subspan(offset[3] + cursor[3], 1)));
    });
    const std::array attempted{q::DecodeRow{graph[0], ids[offset[0] + cursor[0]]},
                               q::DecodeRow{graph[1], ids[offset[1] + cursor[1]]}};
    // Fails only the QSA controls, after the rest of the compact H2D panel was queued.
    retryable(attempted.size() * sizeof(ninfer::ops::QsaAppendLane), "upload QSA lane controls", [&] {
        static_cast<void>(p.decode(attempted));
    });
    for (int i = 0; i < 4; ++i) same_state(graph[i], eager[i], cursor[i]);
    const auto round = [&](std::initializer_list<int> members, int bad = -1) {
        std::vector<q::DecodeRow> gr, er;
        for (const int i : members) {
            gr.push_back({graph[i], ids[offset[i] + cursor[i]]});
            er.push_back({eager[i], gr.back().token});
        }
        const auto run = [&](auto& rows, q::DecodeExecution route) {
            const auto result = Access::decode(p, rows, route, nullptr, bad);
            for (int r = 0; r < static_cast<int>(rows.size()); ++r) {
                require(result.healthy[r] == (r != bad), "bad QSA status was not row-local");
                if (r == bad) continue;
                const auto x = result.logits.slice(1, r, 1).slice(0, 0, q::kTokenDomain);
                const auto y = p.tail(rows[r].lane);
                HIP_CHECK(hipMemcpyAsync(tail_a.data(), x.data, x.bytes(), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipMemcpyAsync(tail_b.data(), y.data, y.bytes(), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                require(std::memcmp(tail_a.data(), tail_b.data(), x.bytes()) == 0,
                        "retained tail did not match compact row");
            }
        };
        run(gr, q::DecodeExecution::Graph);
        // The eager mirror is still untouched: compare each idle graph lane to its old image.
        for (int i = 0; i < 4; ++i)
            if (p.healthy(graph[i]) && std::ranges::find(members, i) == members.end())
                same_state(graph[i], eager[i], cursor[i]);
        run(er, q::DecodeExecution::EagerDiagnostic);
        int r = 0;
        for (const int i : members) {
            if (r++ != bad) same_state(graph[i], eager[i], ++cursor[i]);
        }
    };
    round({3, 1, 0, 2});
    round({2});
    round({0, 3, 2});
    p.close(graph[1]); p.close(eager[1]);
    offset[1] = 360; cursor[1] = 63;
    open(1);
    round({1, 2, 0, 3});
    round({2, 3}, 0);
    round({3});
    for (int i = 0; i < 4; ++i) { p.close(graph[i]); p.close(eager[i]); }
    std::cout << "prefill and graph ingress failures preserved live continuations; "
                 "interleaved B4/B1/B3/B4 + recycle + bad QSA row: exact committed state and tails\n";
}

void residual(q::Program& p, ninfer::DeviceContext& device, const char* phase) {
    const auto& m = p.memory();
    const auto free = device.available_vram();
    const auto used = m.free_at_ready > free ? m.free_at_ready - free : 0;
    std::cout << "memory phase=" << phase << " free=" << free << " residual=" << used << '\n';
    require(used <= m.startup.driver_allowance_bytes, "lazy runtime residency exceeded driver allowance");
    require(free >= m.headroom_bytes + m.startup.device_reservation_bytes() - m.startup.driver_allowance_bytes,
            "runtime consumed caller headroom or a reserved component");
}

class RoundEvents {
public:
    explicit RoundEvents(hipStream_t stream) : stream_(stream) {
        for (auto& event : events_) HIP_CHECK(hipEventCreate(&event));
    }
    ~RoundEvents() { for (auto event : events_) HIP_CHECK(hipEventDestroy(event)); }
    void mark(const char* name) {
        const auto i = used_++;
        names_.at(i) = name;
        HIP_CHECK(hipEventRecord(events_.at(i), stream_));
    }
    void report() const {
        std::map<std::string_view, double> total;
        double sum = 0;
        for (std::size_t i = 1; i < used_; ++i) {
            float ms;
            HIP_CHECK(hipEventElapsedTime(&ms, events_[i - 1], events_[i]));
            total[names_[i]] += ms;
            sum += ms;
        }
        for (const auto& [name, ms] : total) std::cout << "  " << name << ": " << ms << " ms\n";
        std::cout << "  eager diagnostic event span: " << sum << " ms\n";
    }
private:
    hipStream_t stream_;
    std::array<hipEvent_t, 640> events_{};
    std::array<const char*, 640> names_{};
    std::size_t used_ = 0;
};

void bench(q::Program& program, ninfer::DeviceContext& device, int lanes, Ids ids, Ids held_out) {
    constexpr int prefix = 4096, warmup = 4, timed = 48, rounds = warmup + timed;
    using Access = q::ProgramParityAccess;
    require(ids.size() >= prefix && held_out.size() >= static_cast<std::size_t>(rounds * lanes),
            "bench needs a 4K prefix and a separate held-out suffix per lane");
    for (const bool cold : {false, true}) {
        std::vector<q::DecodeRow> rows;
        for (int lane = 0; lane < lanes; ++lane) {
            program.open(lane, prefix + rounds + 1);
            static_cast<void>(program.prefill_chunk(lane, ids.first(prefix)));
            if (!cold && lane == 0) residual(program, device, "first-4k-prefill");
            rows.push_back({lane, 0});
        }
        q::DecodeTrace trace;
        auto start = std::chrono::steady_clock::now();
        auto before = Access::ple_counters(program);
        for (int i = 0; i < rounds; ++i) {
            for (auto& row : rows)
                row.token = cold ? held_out[row.lane * rounds + i] : ids[19 * row.lane + i];
            if (i == warmup) {
                before = Access::ple_counters(program);
                trace.gather_ms = 0;
                start = std::chrono::steady_clock::now();
            }
            check_rows(Access::decode(program, rows, q::DecodeExecution::Graph, &trace), rows.size());
            if (!cold && i == 0) residual(program, device, "first-max-B-graph-after-4k");
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto after = Access::ple_counters(program);
        require(!cold || after[3] > before[3], "held-out panel induced no PLE storage reads");
        std::cout << (cold ? "held-out cold-demand" : "warm-PLE") << " forced decode C=" << lanes
                  << " prefix=" << prefix << " rounds=" << timed << " tok/s=" << timed * lanes / seconds
                  << " row_accesses=" << after[0] - before[0] << " cache_hits=" << after[1] - before[1]
                  << " ram_hits=" << after[2] - before[2] << " storage_pages=" << after[3] - before[3]
                  << " gather_ms=" << trace.gather_ms << '\n';
        if (!cold && lanes == 1) {
            RoundEvents events(device.stream);
            q::DecodeTrace attribution{.mark = [&](const char* name, hipStream_t) { events.mark(name); }};
            rows[0].token = ids[rounds];
            check_rows(Access::decode(program, rows, q::DecodeExecution::EagerDiagnostic, &attribution), 1);
            std::cout << "C1 attribution (HIP event intervals, eager; PLE gather " << attribution.gather_ms
                      << " ms):\n";
            events.report();
        }
        for (int lane = 0; lane < lanes; ++lane) {
            require(program.position(lane) == prefix + rounds + (!cold && lanes == 1), "bench frontier mismatch");
            program.close(lane);
        }
    }
}

void generate(q::Program& program, const q3::Frontend& frontend, ninfer::DeviceContext& device) {
    const auto stream = device.stream;
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    ninfer::ChatMessage user;
    user.parts.push_back({.text = "What is the capital of France? Answer in one short sentence."});
    input.messages.push_back(std::move(user));
    auto prompt = frontend.prepare(std::move(input));
    const auto& ids = q3::PreparedPromptAccess::view(prompt).token_ids;
    auto output = frontend.make_output_session(prompt, {});
    constexpr int limit = 48;
    program.open(0, static_cast<int>(ids.size()) + limit);
    auto logits = program.prefill_chunk(0, ids);
    residual(program, device, "generate-prefill");
    // Materialize the diagnostic sampler inside its startup reservation, before measuring
    // first-use driver residency. Production sampling is wired by the Engine stage.
    ninfer::DeviceArena sampler(program.memory().startup.sampler_bytes);
    auto device_token = sampler.alloc(ninfer::DType::I32, {1});
    auto position = sampler.alloc(ninfer::DType::I32, {1});
    const auto config = sampler.alloc_bytes(sizeof(ninfer::ops::SamplingConfig));
    const ninfer::ops::SamplingConfig greedy{};
    HIP_CHECK(hipMemcpyAsync(config.data, &greedy, sizeof(greedy), hipMemcpyHostToDevice, stream));
    const auto bytes = ninfer::ops::sampling_workspace_capacity_bytes(q::kTokenDomain, 1, 1);
    ninfer::WorkspaceArena scratch(sampler.alloc_bytes(bytes));
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto before = device.available_vram();
    std::string text;
    for (int i = 0; i < limit; ++i) {
        HIP_CHECK(hipMemcpyAsync(position.data, &i, sizeof(i), hipMemcpyHostToDevice, stream));
        ninfer::ops::sample(logits, device_token, q::kTokenDomain,
                            static_cast<const ninfer::ops::SamplingConfig*>(config.data), position,
                            ninfer::ops::kSamplePurposeDecode, scratch, stream);
        std::int32_t token = -1;
        HIP_CHECK(hipMemcpyAsync(&token, device_token.data, sizeof(token), hipMemcpyDeviceToHost,
                                 stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        if (i == 0) {
            const auto after = device.available_vram();
            std::cout << "first sampler driver_delta=" << (before > after ? before - after : 0) << '\n';
            require(after + program.memory().startup.driver_allowance_bytes >= before,
                    "sampler first use exceeded driver allowance");
        }
        const auto decision = output.preview({&token, 1}, limit - i, ninfer::FinishReason::OutputLimit);
        for (const auto& delta : output.commit_preview()) text += delta.text;
        if (decision.finished()) {
            std::cout << "greedy generated=" << i + 1 << " final_token=" << token << " text=" << text << '\n';
            require(decision.finish_reason == ninfer::FinishReason::StopToken &&
                        text.find("Paris") != std::string::npos, "greedy generation did not answer and end at EOS");
            return;
        }
        const q::DecodeRow row{0, token};
        const auto result = program.decode({&row, 1});
        check_rows(result, 1);
        logits = result.logits;
        if (i == 0) {
            const auto& m = program.memory();
            const auto free = device.available_vram();
            const auto accounted = free + m.startup.sampler_bytes;
            const auto used = m.free_at_ready > accounted ? m.free_at_ready - accounted : 0;
            std::cout << "memory phase=prefill-sample-decode free=" << free << " residual=" << used << '\n';
            require(used <= m.startup.driver_allowance_bytes && free >= m.headroom_bytes,
                    "sampler and decode consumed external headroom or exceeded driver allowance");
        }
    }
    throw std::runtime_error("generation missed EOS");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        const bool sizing = mode == "size" || mode == "size-required" || mode == "size-plan";
        const int expected = mode == "size-plan" ? 9 : mode == "size-required" ? 8 :
            mode == "bench" || sizing ? 7 :
            mode == "teacher" || mode == "teacher-tq" || mode == "compact" ? 6 : 4;
        if (argc < expected || argc > expected + (mode == "size" ? 2 : 0) ||
            (!sizing && mode != "bench" && mode != "teacher" && mode != "teacher-tq" &&
             mode != "compact" && mode != "generate")) {
            std::cerr << "Usage: ninfer_qwen4_decode_qual MODE ARTIFACT TABLE [args]\n"
                         "  teacher|teacher-tq|compact: TOKENS.i32 OUT_DIR\n"
                         "  bench: PREFIX.i32 HELD_OUT.i32 LANES\n"
                         "  generate: no args\n"
                         "  size: CONTEXT LANES CHUNK [KV_TOKENS [EXPERT_CAP_MiB]]\n"
                         "  size-required: CONTEXT LANES CHUNK HEADROOM_MiB\n"
                         "  size-plan: CONTEXT LANES CHUNK RAM_MiB NGRAM_MiB (companion; reserve disk)\n";
            return 2;
        }
        q::ProgramOptions options;
        if (mode == "teacher-tq") options.codec = ninfer::KvCacheFormat::TqK4V3;
        if (mode == "teacher" || mode == "teacher-tq" || mode == "compact" || mode == "generate") {
            options.context_tokens = options.prefill_chunk = 128;
            options.lanes = mode == "compact" ? 12 : 1;
            options.prefill_activation = ninfer::ops::MoeActivationProfile::A16;
        } else if (mode == "bench") {
            options.context_tokens = 4160;
            options.prefill_chunk = 4096;
            options.lanes = std::stoi(argv[6]);
        } else {
            options.context_tokens = std::stoi(argv[4]);
            options.lanes = std::stoi(argv[5]);
            options.prefill_chunk = std::stoi(argv[6]);
            if (mode == "size-required") options.headroom_bytes = std::stoull(argv[7]) << 20;
            else if (mode == "size-plan") {
                options.reserve_dflash = true;
                options.reserve_kv_ram_bytes = std::stoull(argv[7]) << 20;
                options.reserve_kv_disk = true;
                options.ngram_ram_bytes = std::stoull(argv[8]) << 20;
            } else {
                if (argc > 7) options.kv_capacity_tokens = std::stoi(argv[7]);
                if (argc > 8) options.diagnostic_expert_cap_bytes = std::stoull(argv[8]) << 20;
            }
        }
        ninfer::DeviceContext device;
        const ninfer::artifact::Reader reader(argv[2]);
        const leaf::LoadedModel model(reader, device);
        q::Program program(device, model.view(), q::ExpertRecordSource(model.expert_records()),
                           model.ngram_constants(), argv[3], options);
        report(program, device);
        if (sizing) {
            program.open(0, 1);
            const q::DecodeRow row{0, 1000};
            check_rows(program.decode({&row, 1}), 1);
            residual(program, device, "first-sizing-replay");
        }
        if (mode == "teacher" || mode == "teacher-tq")
            teacher(program, device.stream, load_ids(argv[4]), argv[5]);
        if (mode == "compact") {
            const auto ids = load_ids(argv[4]);
            compact(program, device.stream, ids, argv[5]);
            interleaved(program, device.stream, ids);
            residual(program, device, "compact-and-recycle");
        }
        if (mode == "bench") bench(program, device, options.lanes, load_ids(argv[4]), load_ids(argv[5]));
        if (mode == "generate") generate(program, q3::make_frontend(model.frontend_resources(), false), device);
    } catch (const q::AutomaticCapacityError& e) {
        std::cerr << "Qwen4 decode qual: " << e.what() << '\n';
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "Qwen4 decode qual: " << e.what() << '\n';
        return 1;
    }
}
