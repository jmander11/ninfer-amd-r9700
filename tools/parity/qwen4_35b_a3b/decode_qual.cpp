#include "core/device.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "targets/qwen4/impl/runtime/program.h"
#include "targets/qwen4/impl/runtime/speculation.h"
#include "targets/qwen4_35b_a3b/impl/expert_placement_prior.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <ninfer/targets/qwen3/prepared_prompt.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
// Only the qualification owner thread submits runtime H2D copies on this stream.
thread_local std::size_t fail_h2d_bytes = 0;
} // namespace

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind,
                                            hipStream_t);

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
        auto& s             = program.state_;
        const auto frontier = s.position(lane);
        if (frontier < 1 || frontier > 2 * kPagedKVPageSize)
            throw std::logic_error("bad fixture position");
        auto* out       = static_cast<std::byte*>(dst.data());
        const auto copy = [&](const Tensor& x) {
            HIP_CHECK(hipMemcpyAsync(out, x.data, x.bytes(), hipMemcpyDeviceToHost, s.stream_));
            out += x.bytes();
        };
        for (int l = 0; l < kGdnLayers; ++l) {
            copy(s.gdn_.conv_slot(l, lane));
            copy(s.gdn_.recurrent_slot(l, lane));
        }
        const int ple = program.forward_.spec_ ? program.feeder_.committed_conv_slot(lane) : lane;
        copy(s.ple_history_.slice(2, ple, 1));
        copy(s.tail(lane));
        // Raw index keys and positions of the unsealed block; unused slots stay zero.
        const auto open = s.active(lane).open_block(frontier);
        if (open.bytes > open_bytes) throw std::logic_error("bad fixture QSA layer count");
        std::memset(out, 0, open_bytes);
        if (open.bytes)
            HIP_CHECK(hipMemcpyAsync(out, open.data, open.bytes, hipMemcpyDeviceToHost, s.stream_));
        out += open_bytes;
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
        unsigned index    = 0;
        for (const auto& plane : layout.storage.planes) {
            const auto& p   = plane.spec;
            const auto elem = dtype_size(p.dtype);
            const auto row  = elem * p.leading_extent;
            // The sealed-key planes follow the core planes: only complete blocks are committed.
            const unsigned count = index >= 4 * kQsaLayers
                                       ? committed / ops::kQsaBlockTokens * ops::kQsaBlockTokens
                                       : committed;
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

    static void mean_tap_prefill(Program& program, std::span<const TokenId> ids) {
        auto& f         = program.forward_;
        const int count = ids.size();
        if (!f.spec_ || count > kDflashWindow)
            throw std::invalid_argument("invalid tap control extent");
        PinnedHostBuffer residual(static_cast<std::size_t>(count) * kHidden * 4 *
                                  sizeof(std::uint16_t));
        PinnedHostBuffer features(static_cast<std::size_t>(count) * kDflashFeatures *
                                  sizeof(std::uint16_t));
        auto* source = static_cast<std::uint16_t*>(residual.data());
        auto* mean   = static_cast<std::uint16_t*>(features.data());
        const PrefillTrace trace{.after_layer = [&](int layer, const Tensor& x, int,
                                                    hipStream_t stream) {
            const auto it = std::ranges::find(kDflashFeatureLayers, layer);
            if (it != kDflashFeatureLayers.end()) {
                HIP_CHECK(hipMemcpyAsync(source, x.data, x.bytes(), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                const int tap = static_cast<int>(it - kDflashFeatureLayers.begin());
                for (int t = 0; t < count; ++t) {
                    for (int h = 0; h < kHidden; ++h) {
                        float sum = 0;
                        for (int s = 0; s < 4; ++s) {
                            sum += std::bit_cast<float>(
                                std::uint32_t(source[(t * 4 + s) * kHidden + h]) << 16);
                        }
                        const auto word = std::bit_cast<std::uint32_t>(sum * 0.25F);
                        mean[t * kDflashFeatures + tap * kHidden + h] =
                            (word + 0x7fff + ((word >> 16) & 1)) >> 16;
                    }
                }
            }
            if (layer == kLayers - 1) {
                const auto taps = f.spec_->feature_panel(count);
                HIP_CHECK(
                    hipMemcpyAsync(taps.data, mean, taps.bytes(), hipMemcpyHostToDevice, stream));
            }
        }};
        f.run_chunk(0, ids, &trace, true);
    }

    static Tensor verify_logits(Program& p, int width, int rows) {
        auto& f = p.forward_;
        return f.layout_.logits.bind(f.storage()).slice(1, 0, width * rows);
    }

    static Tensor verify_taps(Program& p, int column, int count) {
        auto& s = *p.forward_.spec_;
        return s.layout.taps.bind(s.storage())
            .slice(1, column, count)
            .view({kDflashFeatures, count, 1});
    }

    static void append_control_taps(Program& p, Tensor features, int lane, int first) {
        auto& f = p.forward_;
        auto& s = *f.spec_;
        // Bypass the pending-tap save/compaction and its position/lane ingress.
        const int count = features.ne[1];
        std::array<int, kDflashWidth> host_pos{};
        std::iota(host_pos.begin(), host_pos.end(), first);
        DeviceArena operands(768);
        auto positions = operands.alloc(DType::I32, {count, 1});
        auto counts    = operands.alloc(DType::I32, {1});
        auto lanes     = operands.alloc(DType::I32, {1});
        HIP_CHECK(hipMemcpyAsync(positions.data, host_pos.data(), positions.bytes(),
                                 hipMemcpyHostToDevice, f.stream_));
        HIP_CHECK(
            hipMemcpyAsync(counts.data, &count, counts.bytes(), hipMemcpyHostToDevice, f.stream_));
        HIP_CHECK(
            hipMemcpyAsync(lanes.data, &lane, lanes.bytes(), hipMemcpyHostToDevice, f.stream_));
        s.drafter->append(features, positions, counts, lanes);
        HIP_CHECK(hipStreamSynchronize(f.stream_));
    }

    static void set_pending_taps(Program& p, int lane, int count) {
        p.state_.members_[lane].draft_pending = count;
    }

    static void score_a16(Program& p, int lane, std::span<const TokenId> ids,
                          const PrefillTrace& trace) {
        auto& f            = p.forward_;
        const auto profile = std::exchange(f.profile_, ops::MoeActivationProfile::A16);
        (void)f.score(lane, ids, &trace);
        f.profile_ = profile;
    }

    static constexpr std::size_t page_bytes = 6400 * kPagedKVPageSize;
    static constexpr std::size_t open_bytes =
        (ops::kQsaBlockTokens - 1) * ops::qsa_open_slot_bytes(kQsaLayers);
    static constexpr std::size_t bytes =
        kGdnLayers * (kGdnConvChannels * (kGdnConvKernel - 1) * sizeof(std::uint16_t) +
                      kGdnHeadDim * kGdnHeadDim * kGdnValueHeads * sizeof(float)) +
        (ops::kPleHistory * kPleChannels + kTokenDomain) * sizeof(std::uint16_t) + open_bytes +
        2 * page_bytes;
};
} // namespace ninfer::targets::qwen4

namespace {
namespace q    = ninfer::targets::qwen4;
namespace q3   = ninfer::targets::qwen3;
namespace leaf = ninfer::targets::qwen4_35b_a3b;
namespace fs   = std::filesystem;
using ninfer::Tensor;
using nlohmann::json;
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
              << " ram_registration=" << m.startup.ram_registration_bytes
              << " disk_staging=" << m.startup.disk_staging_bytes
              << " tier_host=" << m.startup.tier_host_bytes
              << " runtime_reservation=" << m.startup.device_reservation_bytes()
              << " first_over_pages=" << m.first_over_pages << " state_bytes=" << m.state_bytes
              << " forward_bytes=" << m.forward_bytes << " pool_bytes=" << m.pool_bytes
              << " free_before_graphs=" << m.free_before_graphs
              << " free_after_graphs=" << m.free_after_graphs
              << " free_at_ready=" << m.free_at_ready
              << " resident_expert_bytes=" << m.resident_expert_bytes
              << " host_expert_bytes=" << m.host_expert_bytes << '\n'
              << std::flush;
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
        const q::PrefillTrace trace{
            .logits = [&](const Tensor& x, int, hipStream_t s) { logits.append(x, s); }};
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
            const auto result =
                graph ? program.decode({&row, 1}) : program.decode_eager_diagnostic({&row, 1});
            check_rows(result, 1);
            require(program.position(0) == i + 1, "unexpected C1 frontier");
            (graph ? decode : eager).append(result.logits, stream);
        }
        program.close(0);
    }
}

void prefill(q::Program& program, int lane, Ids ids) {
    require(!ids.empty(), "empty diagnostic prompt");
    while (!ids.empty()) {
        const auto count =
            std::min(ids.size(), static_cast<std::size_t>(program.prefill_chunk_limit()));
        static_cast<void>(program.prefill_chunk(lane, ids.first(count), count == ids.size()));
        ids = ids.subspan(count);
    }
}

void write_json(const fs::path& path, const json& value) {
    std::ofstream out(path);
    out << value.dump(2) << '\n';
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

// These rows are logical next-token distributions over the sampled text domain, excluding
// artifact padding. Retrieve only the teacher-forced answer rows, or stream the full panel.
void forced_panel(q::Program& program, hipStream_t stream, Ids ids, const fs::path& out,
                  int sequences, int prefix, bool retrieval) {
    fs::create_directories(out);
    const auto length = ids.size() / sequences;
    ninfer::PinnedHostBuffer logits(q::kTokenDomain * sizeof(std::uint16_t));
    std::vector<float> logprobs(q::kTokenDomain);
    std::ofstream panel;
    if (!retrieval) {
        panel.exceptions(std::ios::badbit | std::ios::failbit);
        panel.open(out / "logprobs.f32", std::ios::binary);
    }
    json report = json::array();
    for (int s = 0; s < sequences; ++s) {
        const auto tokens = ids.subspan(s * length, length);
        program.open(0, static_cast<int>(length));
        const auto t0 = std::chrono::steady_clock::now();
        prefill(program, 0, tokens.first(prefix));
        const double prefill_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        json positions = json::array();
        for (std::size_t p = prefix - 1; p + 1 < length; ++p) {
            if (p >= static_cast<std::size_t>(prefix)) {
                const q::DecodeRow row{0, tokens[p]};
                check_rows(program.decode({&row, 1}), 1);
            }
            const auto target = tokens[p + 1];
            require(target >= 0 && target < q::kTokenDomain, "forced token outside sampled domain");
            const auto tail = program.tail(0);
            HIP_CHECK(hipMemcpyAsync(logits.data(), tail.data, logits.size(), hipMemcpyDeviceToHost,
                                     stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            const auto* words = static_cast<const std::uint16_t*>(logits.data());
            const auto value  = [&](int v) {
                return std::bit_cast<float>(std::uint32_t(words[v]) << 16);
            };
            int argmax = 0;
            for (int v = 1; v < q::kTokenDomain; ++v)
                if (value(v) > value(argmax)) argmax = v;
            const double max = value(argmax);
            double sum       = 0;
            for (int v = 0; v < q::kTokenDomain; ++v) sum += std::exp(double(value(v)) - max);
            const double denom = max + std::log(sum);
            require(std::isfinite(denom), "nonfinite forced logprob normalization");
            positions.push_back({{"position", p},
                                 {"target", target},
                                 {"argmax", argmax},
                                 {"argmax_logprob", max - denom},
                                 {"target_logprob", value(target) - denom}});
            if (!retrieval) {
                for (int v = 0; v < q::kTokenDomain; ++v) logprobs[v] = float(value(v) - denom);
                panel.write(reinterpret_cast<const char*>(logprobs.data()),
                            logprobs.size() * sizeof(float));
            }
        }
        report.push_back(
            {{"sequence", s}, {"prefill_seconds", prefill_s}, {"positions", std::move(positions)}});
        program.close(0);
    }
    if (!retrieval) panel.close();
    write_json(out / (retrieval ? "retrieval.json" : "decode_forced.json"),
               {{"context_tokens", program.memory().context_tokens},
                {"native_context_limit", q::kMaxContext},
                {"tokens_per_sequence", length},
                {"prefill_tokens", prefix},
                {"shape", {sequences, length - prefix, q::kTokenDomain}},
                {"sequences", std::move(report)}});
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
                    const auto result =
                        replay ? program.decode(rows) : program.decode_eager_diagnostic(rows);
                    check_rows(result, rows.size());
                    for (int i = 0; i < b; ++i) {
                        const int lane = lanes[i];
                        require(program.position(lane) ==
                                    static_cast<int>(prompt(lane).size()) + j + 1,
                                "compact publication applied to the wrong lane");
                        (replay ? graph : eager)
                            .append(result.logits.slice(1, (i + b - j % b) % b, 1), stream);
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
        require(p.position(a) == position && p.position(b) == position,
                "interleaved frontier mismatch");
        Access::read_state(p, a, lhs);
        Access::read_state(p, b, rhs);
        require(std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0,
                "interleaved GDN/PLE/committed QSA/tail mismatch");
    };
    const auto retryable = [&](std::size_t fail_bytes, std::string_view diagnostic, auto&& submit) {
        fail_h2d_bytes = fail_bytes;
        bool rejected  = false;
        try {
            submit();
        } catch (const std::runtime_error& e) {
            rejected = std::string_view(e.what()).starts_with(diagnostic);
        }
        const auto injected = fail_h2d_bytes == 0;
        fail_h2d_bytes      = 0;
        require(injected && rejected, "expected injected H2D submission error");
    };
    retryable(SIZE_MAX, "upload staged embedding", [&] {
        static_cast<void>(p.prefill_chunk(graph[3], ids.subspan(offset[3] + cursor[3], 1)));
    });
    const std::array attempted{q::DecodeRow{graph[0], ids[offset[0] + cursor[0]]},
                               q::DecodeRow{graph[1], ids[offset[1] + cursor[1]]}};
    // Fails only the QSA controls, after the rest of the compact H2D panel was queued.
    retryable(attempted.size() * sizeof(ninfer::ops::QsaAppendLane), "upload QSA lane controls",
              [&] { static_cast<void>(p.decode(attempted)); });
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
                HIP_CHECK(hipMemcpyAsync(tail_a.data(), x.data, x.bytes(), hipMemcpyDeviceToHost,
                                         stream));
                HIP_CHECK(hipMemcpyAsync(tail_b.data(), y.data, y.bytes(), hipMemcpyDeviceToHost,
                                         stream));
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
    // Qwen4 schedules separate prefill quanta: interleave a fifth history's chunks with
    // B2 forwards and compare its continuation with the exact same chunk cuts in isolation.
    constexpr int live_prefill = 6, control_prefill = 8, prefill_offset = 0;
    p.open(live_prefill, 80);
    p.open(control_prefill, 80);
    int prefilled = 0;
    for (int chunk : {20, 23, 22}) {
        static_cast<void>(
            p.prefill_chunk(live_prefill, ids.subspan(prefill_offset + prefilled, chunk)));
        prefilled += chunk;
        round({0, 3});
    }
    prefilled = 0;
    for (int chunk : {20, 23, 22}) {
        static_cast<void>(
            p.prefill_chunk(control_prefill, ids.subspan(prefill_offset + prefilled, chunk)));
        prefilled += chunk;
    }
    same_state(live_prefill, control_prefill, prefilled);
    p.close(live_prefill);
    p.close(control_prefill);
    p.close(graph[1]);
    p.close(eager[1]);
    offset[1] = 360;
    cursor[1] = 63;
    open(1);
    round({1, 2, 0, 3});
    round({2, 3}, 0);
    round({3});
    for (int i = 0; i < 4; ++i) {
        p.close(graph[i]);
        p.close(eager[i]);
    }
    std::cout << "prefill and graph ingress failures preserved live continuations; "
                 "B4/B1/B3/B2/B4 with live interleaved prefill, recycle and bad QSA row: exact "
                 "state and tails\n";
}

void residual(q::Program& p, ninfer::DeviceContext& device, const char* phase) {
    const auto& m   = p.memory();
    const auto free = device.available_vram();
    const auto used = m.free_at_ready > free ? m.free_at_ready - free : 0;
    std::cout << "memory phase=" << phase << " free=" << free << " residual=" << used << '\n';
    require(used <= m.startup.driver_allowance_bytes,
            "lazy runtime residency exceeded driver allowance");
    require(free >= m.headroom_bytes + m.startup.device_reservation_bytes() -
                        m.startup.driver_allowance_bytes,
            "runtime consumed caller headroom or a reserved component");
}

class RoundEvents {
public:
    explicit RoundEvents(hipStream_t stream) : stream_(stream) {
        for (auto& event : events_) HIP_CHECK(hipEventCreate(&event));
    }

    ~RoundEvents() {
        for (auto event : events_) HIP_CHECK(hipEventDestroy(event));
    }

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

void bench(q::Program& program, ninfer::DeviceContext& device, int lanes, Ids ids, Ids held_out,
           int prefix = 4096) {
    constexpr int warmup = 4, timed = 48, rounds = warmup + timed;
    using Access = q::ProgramParityAccess;
    require(ids.size() >= static_cast<std::size_t>(prefix) &&
                held_out.size() >= static_cast<std::size_t>(rounds * lanes),
            "bench needs the named prefix and a separate held-out suffix per lane");
    // Warm graph and eager use identical prefix-derived anchors: no profiling events in the
    // timed loops. Cold demand is a separate graph sample, not compared as an eager speed ratio.
    for (const auto& [cold, route] :
         std::array{std::pair{false, q::DecodeExecution::Graph},
                    std::pair{false, q::DecodeExecution::EagerDiagnostic},
                    std::pair{true, q::DecodeExecution::Graph}}) {
        const bool graph = route == q::DecodeExecution::Graph;
        std::vector<q::DecodeRow> rows;
        const auto prefill_begin = std::chrono::steady_clock::now();
        for (int lane = 0; lane < lanes; ++lane) {
            program.open(lane, prefix + rounds + 1);
            prefill(program, lane, ids.first(prefix));
            if (!cold && graph && lane == 0) residual(program, device, "first-prefill");
            rows.push_back({lane, 0});
        }
        q::DecodeTrace trace;
        auto start                 = std::chrono::steady_clock::now();
        const auto prefill_seconds = std::chrono::duration<double>(start - prefill_begin).count();
        auto before                = Access::ple_counters(program);
        for (int i = 0; i < rounds; ++i) {
            for (auto& row : rows)
                row.token =
                    cold ? held_out[row.lane * rounds + i] : ids[(19 * row.lane + i) % prefix];
            if (i == warmup) {
                before          = Access::ple_counters(program);
                trace.gather_ms = 0;
                start           = std::chrono::steady_clock::now();
            }
            check_rows(Access::decode(program, rows, route, &trace), rows.size());
            if (!cold && graph && i == 0)
                residual(program, device, "first-max-B-graph-after-prefill");
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto after = Access::ple_counters(program);
        require(!cold || after[3] > before[3], "held-out panel induced no PLE storage reads");
        std::cout << (cold ? "held-out cold-demand" : "warm-PLE") << " forced decode C=" << lanes
                  << " prefix=" << prefix << " route=" << (graph ? "graph" : "eager")
                  << " prefill_s=" << prefill_seconds << " rounds=" << timed
                  << " decode_s=" << seconds << " tok/s=" << timed * lanes / seconds
                  << " row_accesses=" << after[0] - before[0]
                  << " cache_hits=" << after[1] - before[1] << " ram_hits=" << after[2] - before[2]
                  << " storage_pages=" << after[3] - before[3] << " gather_ms=" << trace.gather_ms
                  << '\n';
        if (!cold && !graph) {
            RoundEvents events(device.stream);
            q::DecodeTrace attribution{
                .mark = [&](const char* name, hipStream_t) { events.mark(name); }};
            for (auto& row : rows) row.token = ids[rounds % prefix];
            check_rows(
                Access::decode(program, rows, q::DecodeExecution::EagerDiagnostic, &attribution),
                rows.size());
            std::cout << "Attribution (HIP event intervals, eager; PLE gather "
                      << attribution.gather_ms << " ms):\n";
            events.report();
        }
        for (int lane = 0; lane < lanes; ++lane) {
            require(program.position(lane) == prefix + rounds + (!cold && !graph),
                    "bench frontier mismatch");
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
    auto prompt         = frontend.prepare(std::move(input));
    const auto& ids     = q3::PreparedPromptAccess::view(prompt).token_ids;
    auto output         = frontend.make_output_session(prompt, {});
    constexpr int limit = 48;
    program.open(0, static_cast<int>(ids.size()) + limit);
    auto logits = program.prefill_chunk(0, ids);
    residual(program, device, "generate-prefill");
    // Materialize the diagnostic sampler inside its startup reservation, before measuring
    // first-use driver residency. Production sampling is wired by the Engine stage.
    ninfer::DeviceArena sampler(program.memory().startup.sampler_bytes);
    auto device_token = sampler.alloc(ninfer::DType::I32, {1});
    auto position     = sampler.alloc(ninfer::DType::I32, {1});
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
            std::cout << "first sampler driver_delta=" << (before > after ? before - after : 0)
                      << '\n';
            require(after + program.memory().startup.driver_allowance_bytes >= before,
                    "sampler first use exceeded driver allowance");
        }
        const auto decision =
            output.preview({&token, 1}, limit - i, ninfer::FinishReason::OutputLimit);
        for (const auto& delta : output.commit_preview()) text += delta.text;
        if (decision.finished()) {
            std::cout << "greedy generated=" << i + 1 << " final_token=" << token
                      << " text=" << text << '\n';
            require(decision.finish_reason == ninfer::FinishReason::StopToken &&
                        text.find("Paris") != std::string::npos,
                    "greedy generation did not answer and end at EOS");
            return;
        }
        const q::DecodeRow row{0, token};
        const auto result = program.decode({&row, 1});
        check_rows(result, 1);
        logits = result.logits;
        if (i == 0) {
            const auto& m        = program.memory();
            const auto free      = device.available_vram();
            const auto accounted = free + m.startup.sampler_bytes;
            const auto used      = m.free_at_ready > accounted ? m.free_at_ready - accounted : 0;
            std::cout << "memory phase=prefill-sample-decode free=" << free << " residual=" << used
                      << '\n';
            require(used <= m.startup.driver_allowance_bytes && free >= m.headroom_bytes,
                    "sampler and decode consumed external headroom or exceeded driver allowance");
        }
    }
    throw std::runtime_error("generation missed EOS");
}

int tail_argmax(Tensor tail, hipStream_t stream) {
    ninfer::DeviceArena buf(256);
    auto token = buf.alloc(ninfer::DType::I32, {1});
    ninfer::ops::argmax(tail, token, q::kTokenDomain, stream);
    int host;
    HIP_CHECK(hipMemcpyAsync(&host, token.data, sizeof(host), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return host;
}

struct LanePanel {
    fs::path out;
    int lanes, prompt, rounds, warmup = 0, k = 0;
    bool published     = false;
    float temperature  = 0;
    std::uint64_t seed = 0;

    [[nodiscard]] Ids prompt_for(Ids ids, int lane) const {
        return ids.subspan(lane * prompt, prompt);
    }

    [[nodiscard]] int anchor(Ids ids, int lane, int r) const {
        return ids[lanes * prompt + lane * rounds + r];
    }

    [[nodiscard]] int reservation() const {
        return prompt + (published ? rounds * (k + 1) : rounds + k);
    }
};

class WordDigest {
public:
    void add(std::uint32_t word) {
        for (int shift = 0; shift < 32; shift += 8)
            hash_ = (hash_ ^ ((word >> shift) & 255)) * 1099511628211ULL;
    }

    [[nodiscard]] std::string hex() const {
        std::ostringstream out;
        out << std::hex << std::setw(16) << std::setfill('0') << hash_;
        return out.str();
    }
private:
    std::uint64_t hash_ = 14695981039346656037ULL;
};

void lanes_trace(q::Program& p, const LanePanel& cfg, Ids ids) {
    std::vector<q::DecodeRow> rows(cfg.lanes);
    for (int lane = 0; lane < cfg.lanes; ++lane) {
        p.open(lane, cfg.reservation());
        prefill(p, lane, cfg.prompt_for(ids, lane));
        rows[lane].lane = lane;
    }
    for (int r = 0; r < cfg.rounds; ++r) {
        for (auto& row : rows) row.token = cfg.anchor(ids, row.lane, r);
        check_rows(p.decode(rows), rows.size());
    }
    for (const auto& row : rows) {
        require(p.position(row.lane) == cfg.reservation(), "route trace frontier mismatch");
        p.close(row.lane);
    }
}

void lanes_time(q::Program& p, ninfer::DeviceContext& device, const LanePanel& cfg, Ids ids) {
    using namespace ninfer;
    const auto stream = device.stream;
    fs::create_directories(cfg.out);
    const auto scratch_bytes = ops::sampling_workspace_capacity_bytes(q::kTokenDomain, 1, 1);
    DeviceArena sampler(static_cast<std::size_t>(q::kTokenDomain) * cfg.lanes * sizeof(int) +
                        scratch_bytes + 1024);
    auto counts       = sampler.alloc(DType::I32, {q::kTokenDomain, cfg.lanes});
    auto token        = sampler.alloc(DType::I32, {1});
    auto position     = sampler.alloc(DType::I32, {1});
    const auto config = sampler.alloc_bytes(sizeof(ops::SamplingConfig));
    WorkspaceArena scratch(sampler.alloc_bytes(scratch_bytes));
    HIP_CHECK(hipMemsetAsync(counts.data, 0, counts.bytes(), stream));
    std::vector<q::SpecRow> rows(cfg.lanes);
    std::vector<std::vector<TokenId>> generated(cfg.lanes);
    for (int lane = 0; lane < cfg.lanes; ++lane) {
        p.open(lane, cfg.reservation());
        prefill(p, lane, cfg.prompt_for(ids, lane));
        auto& row = rows[lane];
        row       = {lane,
                     0,
                     static_cast<std::uint32_t>(cfg.k + 1),
                     {.temperature       = cfg.temperature,
                      .p_less            = 1,
                      .draft_temperature = 0.4F,
                      .seed              = cfg.seed + lane,
                      .token_counts      = static_cast<int*>(counts.slice(1, lane, 1).data)}};
        if (cfg.published) {
            HIP_CHECK(hipMemcpyAsync(config.data, &row.sampling, sizeof(row.sampling),
                                     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemsetAsync(position.data, 0, sizeof(int), stream));
            ops::sample(p.tail(lane), token, q::kTokenDomain,
                        static_cast<const ops::SamplingConfig*>(config.data), position,
                        ops::kSamplePurposePrefill, scratch, stream);
            HIP_CHECK(hipMemcpyAsync(&row.anchor, token.data, sizeof(TokenId),
                                     hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            generated[lane].push_back(row.anchor);
        }
    }
    const auto before = q::ProgramParityAccess::ple_counters(p);
    WordDigest packets;
    std::vector<std::uint32_t> keep(cfg.lanes);
    std::array<TokenId, q::kMaxLanes*(q::kDflashWidth + 2)> digest_words{};
    json timings                   = json::array();
    double steady_ms               = 0;
    std::uint64_t steady_committed = 0;
    for (int r = 0; r < cfg.rounds; ++r) {
        if (!cfg.published)
            for (auto& row : rows) row.anchor = cfg.anchor(ids, row.lane, r);
        const auto start  = std::chrono::steady_clock::now();
        const auto packet = p.speculate(rows);
        require(packet.width == cfg.k + 1, "lanes-time did not exercise the requested fixed K");
        std::size_t digest_count = 0;
        for (int lane = 0; lane < cfg.lanes; ++lane) {
            require(!packet.errors[lane] && packet.counts[lane] >= 1, "lanes-time verify failed");
            keep[lane] = cfg.published ? packet.counts[lane] : 1;
            const auto outputs =
                packet.tokens.subspan(lane * packet.width, packet.raw_counts[lane]);
            // Save only defined packet slots before resolving the borrowed packet.
            digest_words[digest_count++] = packet.raw_counts[lane];
            digest_words[digest_count++] = static_cast<TokenId>(keep[lane]);
            std::ranges::copy(outputs, digest_words.begin() + digest_count);
            digest_count += outputs.size();
            auto& history = generated[lane];
            history.insert(history.end(), outputs.begin(), outputs.begin() + keep[lane]);
            if (cfg.published)
                rows[lane].anchor = history.back();
            else if (cfg.temperature > 0) {
                // Restore touched counts to the one-column publication, as in the Engine.
                for (const auto id : outputs.subspan(1)) {
                    auto dst = counts.slice(1, lane, 1).slice(0, id, 1);
                    ops::set_i32_scalar(dst, static_cast<int>(std::ranges::count(history, id)),
                                        stream);
                }
            }
        }
        p.resolve_speculation(keep);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        const auto committed = std::accumulate(keep.begin(), keep.end(), std::uint64_t{0});
        timings.push_back(
            {{"wall_ms", ms}, {"verify_ms", packet.replay_ms}, {"published", committed}});
        if (r >= cfg.warmup) {
            steady_ms += ms;
            steady_committed += committed;
        }
        for (const auto word : std::span(digest_words).first(digest_count)) packets.add(word);
    }
    const auto after   = q::ProgramParityAccess::ple_counters(p);
    json count_digests = json::array();
    std::vector<int> actual(q::kTokenDomain), expected(q::kTokenDomain);
    for (int lane = 0; lane < cfg.lanes; ++lane) {
        const auto column = counts.slice(1, lane, 1);
        HIP_CHECK(hipMemcpyAsync(actual.data(), column.data, column.bytes(), hipMemcpyDeviceToHost,
                                 stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        std::ranges::fill(expected, 0);
        if (cfg.temperature > 0)
            for (const auto id : generated[lane]) ++expected.at(id);
        require(actual == expected, "lanes-time token-count rollback diverged from publication");
        WordDigest digest;
        for (const auto value : actual) digest.add(value);
        count_digests.push_back(digest.hex());
        p.close(lane);
    }
    write_json(cfg.out / "lanes_time.json", {{"lanes", cfg.lanes},
                                             {"prompt_tokens", cfg.prompt},
                                             {"rounds", cfg.rounds},
                                             {"warmup", cfg.warmup},
                                             {"k", cfg.k},
                                             {"publish_licensed", cfg.published},
                                             {"temperature", cfg.temperature},
                                             {"seed", cfg.seed},
                                             {"round_timings", std::move(timings)},
                                             {"steady_wall_ms", steady_ms},
                                             {"steady_published", steady_committed},
                                             {"steady_tok_s", 1000 * steady_committed / steady_ms},
                                             {"packet_digest", packets.hex()},
                                             {"count_digests", std::move(count_digests)},
                                             {"ngram_row_accesses", after[0] - before[0]},
                                             {"ngram_cache_hits", after[1] - before[1]},
                                             {"ngram_ram_hits", after[2] - before[2]},
                                             {"ngram_pages_read", after[3] - before[3]}});
}

void tap_gate(q::Program& program, hipStream_t stream, const fs::path& root) {
    using Access   = q::ProgramParityAccess;
    int next_total = 0, mean_total = 0, trials = 0;
    for (const char* name : {"prose", "code", "chat"}) {
        const auto ids = load_ids(root / (std::string(name) + ".i32"));
        int sums[2]{};
        int n = 0;
        for (const int f : {96, 127, 191, 255, 383, 479}) {
            if (f >= static_cast<int>(ids.size())) continue;
            for (int mean = 0; mean < 2; ++mean) {
                program.open(0, f + 8);
                const auto prefix = std::span(ids).first(f);
                if (mean)
                    Access::mean_tap_prefill(program, prefix);
                else
                    static_cast<void>(program.prefill_chunk(0, prefix));
                const std::array rows{q::SpecRow{0, tail_argmax(program.tail(0), stream), 8, {}}};
                const auto result = program.speculate(rows);
                require(result.counts[0] >= 1, "tap gate verify failed");
                sums[mean] += result.accepted[0];
                constexpr std::array<std::uint32_t, 1> discard{0};
                program.resolve_speculation(discard);
                program.close(0);
            }
            ++n;
        }
        next_total += sums[0];
        mean_total += sums[1];
        trials += n;
        std::cout << "tap-gate " << name << " contexts=" << n << " next=" << double(sums[0]) / n
                  << " stream_mean=" << double(sums[1]) / n << '\n';
    }
    std::cout << "tap-gate total contexts=" << trials << " next=" << double(next_total) / trials
              << " stream_mean=" << double(mean_total) / trials << '\n';
    require(next_total > mean_total,
            "next-mixer taps did not beat the stream-mean negative control");
}

void fold_state(q::Program& program, hipStream_t stream, Ids ids, const fs::path& dir,
                bool dflash) {
    using Access = q::ProgramParityAccess;
    fs::create_directories(dir);
    ninfer::PinnedHostBuffer before(Access::bytes), after(Access::bytes);
    int prefix = 0, anchor = -1;
    std::vector<int> inputs, outputs;
    if (dflash) {
        // Try frontiers around a page boundary; choose by licensed depth, never by state error.
        for (int pos : {63, 62, 61, 60, 64, 65, 66, 67, 68, 70, 72, 56}) {
            program.open(0, pos + 16);
            static_cast<void>(program.prefill_chunk(0, ids.first(pos)));
            Access::read_state(program, 0, before);
            anchor = tail_argmax(program.tail(0), stream);
            const std::array rows{q::SpecRow{0, anchor, 8, {}}};
            const auto first = program.speculate(rows);
            if (first.counts[0] >= 3) {
                prefix = pos;
                inputs.assign(first.verified_inputs.begin(), first.verified_inputs.end());
                outputs.assign(first.tokens.begin(), first.tokens.end());
            }
            constexpr std::array<std::uint32_t, 1> discard{0};
            program.resolve_speculation(discard);
            if (prefix) break;
            program.close(0);
        }
        require(prefix != 0, "fold panel requires at least two accepted drafts");
        Access::read_state(program, 0, after);
        require(program.position(0) == prefix &&
                    !std::memcmp(before.data(), after.data(), Access::bytes),
                "zero prefix changed committed model state");
        const std::array rows{q::SpecRow{0, anchor, 8, {}}};
        const auto replay = program.speculate(rows);
        require(std::ranges::equal(replay.tokens, outputs) &&
                    std::ranges::equal(replay.verified_inputs, inputs),
                "zero commit changed the retry's drafter/target result");
        // Keep the anchor and one matched draft; the remainder is unlicensed for publication.
        constexpr std::array<std::uint32_t, 1> partial{2};
        program.resolve_speculation(partial);
        require(program.position(0) == prefix + 2, "partial speculative frontier mismatch");
        const std::array fixture{prefix, inputs[0], inputs[1], outputs[1]};
        std::ofstream(dir / "prefix.i32", std::ios::binary)
            .write(reinterpret_cast<const char*>(fixture.data()), sizeof(fixture));
        Dump(dir / "verify-logits.bf16").append(program.tail(0), stream);
        Access::read_state(program, 0, after);
        std::ofstream(dir / "verify-state.bin", std::ios::binary)
            .write(static_cast<const char*>(after.data()), Access::bytes);
        const std::array next{q::SpecRow{0, outputs[1], 8, {}}};
        const auto continued = program.speculate(next);
        require(continued.extents[0] == 7 && continued.counts[0] >= 1,
                "positive-extent retry setup failed");
        const std::vector proposal(continued.verified_inputs.begin(),
                                   continued.verified_inputs.end());
        const int output = continued.tokens[0];
        constexpr std::array<std::uint32_t, 1> discard{0}, one{1};
        program.resolve_speculation(discard); // now the previous prefix had pending ring features
        constexpr int words = (q::kTokenDomain + 31) / 32;
        std::vector<std::uint32_t> bits(words);
        constexpr int forced = 41;
        bits[forced / 32]    = 1U << (forced % 32);
        ninfer::DeviceArena masks(words * sizeof(std::uint32_t));
        auto mask = masks.alloc(ninfer::DType::I32, {words});
        HIP_CHECK(hipMemcpy(mask.data, bits.data(), mask.bytes(), hipMemcpyHostToDevice));
        const std::array masked{
            q::SpecRow{0,
                       outputs[1],
                       8,
                       {.allowed_token_words = static_cast<const std::uint32_t*>(mask.data)}}};
        const auto root = program.speculate(masked);
        require(root.extents[0] == 0 && root.counts[0] == 1 && root.tokens[0] == forced,
                "one-shot bitset licensed more than the root or selected an ineligible token");
        program.resolve_speculation(discard);
        const auto retry = program.speculate(next);
        require(retry.extents[0] == 7 && retry.tokens[0] == output &&
                    std::ranges::equal(retry.verified_inputs, proposal),
                "pending-tap retry changed the proposal");
        program.resolve_speculation(one);
        std::cout << "verify prefix=" << prefix << " next=" << outputs[1] << " continued=" << output
                  << '\n';
    } else {
        const auto fixture = load_ids(dir / "prefix.i32");
        require(fixture.size() == 4, "eager requires fold-dflash's forced-input fixture");
        prefix = fixture[0];
        program.open(0, prefix + 16);
        static_cast<void>(program.prefill_chunk(0, ids.first(prefix)));
        require(tail_argmax(program.tail(0), stream) == fixture[1], "fold anchor mismatch");
        for (const auto input : std::span(fixture).subspan(1, 2)) {
            const q::DecodeRow row{0, input};
            check_rows(program.decode_eager_diagnostic({&row, 1}), 1);
        }
        Dump(dir / "eager-logits.bf16").append(program.tail(0), stream);
        Access::read_state(program, 0, after);
        std::ofstream(dir / "eager-state.bin", std::ios::binary)
            .write(static_cast<const char*>(after.data()), Access::bytes);
        const q::DecodeRow next{0, fixture[3]};
        const auto next_argmax = tail_argmax(program.tail(0), stream);
        check_rows(program.decode_eager_diagnostic({&next, 1}), 1);
        std::cout << "eager prefix=" << prefix << " next=" << next_argmax
                  << " continued=" << tail_argmax(program.tail(0), stream) << '\n';
    }
    program.close(0);
}

void continuation_parity(q::Program& p, const ninfer::DeviceContext& device, const fs::path& input,
                         bool dflash) {
    const auto ids  = load_ids(input);
    const int limit = dflash ? q::kDflashWindow + 64 : 128;
    auto bytes      = [](ninfer::PinnedHostBuffer& b) {
        return std::span(static_cast<std::byte*>(b.data()), b.size());
    };
    const auto image_size = p.continuation_layout().bytes;
    ninfer::PinnedHostBuffer source_image(image_size), scratch_image(image_size),
        suffix_image(image_size);
    auto save = [&](int lane, ninfer::PinnedHostBuffer& image) {
        std::memset(image.data(), 0, image.size()); // unused tap columns are not represented
        p.pack_continuation(lane, bytes(image), hipMemcpyDeviceToHost, device.stream);
        device.synchronize();
    };
    const auto run = [&](int n) {
        const bool pending = dflash && n > q::kDflashWindow;
        std::vector<int> ledger(ids.begin(), ids.begin() + n);
        p.open(0, limit);
        require(!p.continuation_ready(0), "uncomputed continuation has a readable image");
        const auto prefill = [&](int lane, std::span<const int> tokens) {
            while (!tokens.empty()) {
                const auto part =
                    tokens.first(std::min(tokens.size(), std::size_t(p.prefill_chunk_limit())));
                static_cast<void>(p.prefill_chunk(lane, part));
                tokens = tokens.subspan(part.size());
            }
        };
        prefill(0, ledger);
        int anchor = tail_argmax(p.tail(0), device.stream);
        if (pending) {
            const q::SpecRow row{0, anchor, 8, {}};
            const auto round = p.speculate({&row, 1});
            const auto kept  = static_cast<std::uint32_t>(std::min(round.counts[0], 2));
            require(kept != 0, "no licensed DFlash input prefix");
            ledger.insert(ledger.end(), round.verified_inputs.begin(),
                          round.verified_inputs.begin() + kept);
            anchor = round.tokens[kept - 1];
            p.resolve_speculation({&kept, 1});
        }
        const auto header = p.continuation_header(0);
        require(header.frontier == ledger.size() && (header.draft_pending != 0) == pending,
                "image did not describe the committed ledger and pending taps");
        const auto page_count =
            (header.frontier + ninfer::kPagedKVPageSize - 1) / ninfer::kPagedKVPageSize;
        ninfer::PinnedHostBuffer pages(p.page_image_bytes(page_count)), scratch_pages(pages.size());
        // Two page groups: a split image must carry the same bytes as the lane it came from.
        const auto group_pages = (page_count + 1) / 2;
        const auto starts      = [&](ninfer::PinnedHostBuffer& to) {
            std::vector<std::byte*> out{bytes(to).data()};
            if (page_count > group_pages)
                out.push_back(out.front() + p.page_image_bytes(group_pages));
            return out;
        };
        const auto page_starts = starts(pages), scratch_starts = starts(scratch_pages);
        const ninfer::PagedKVHostGroups page_groups{page_starts, page_count, group_pages};
        const ninfer::PagedKVHostGroups scratch_groups{scratch_starts, page_count, group_pages};
        save(0, source_image);
        const auto checkpoint = p.checkpoint_storage(0, 0);
        p.save_checkpoint(0, 0);
        p.pack_pages(0, page_groups, device.stream);
        device.synchronize();
        const auto equal_source = [&](int lane) {
            const auto restored = p.continuation_header(lane);
            require(restored.frontier == header.frontier &&
                        restored.draft_pending == header.draft_pending,
                    "image lost logical or DFlash pending extent");
            save(lane, scratch_image);
            p.pack_pages(lane, scratch_groups, device.stream);
            device.synchronize();
            require(std::ranges::equal(bytes(source_image), bytes(scratch_image)) &&
                        std::ranges::equal(bytes(pages), bytes(scratch_pages)),
                    "transport changed continuation or a typed QSA plane");
        };
        p.fork_resident(1, 0, limit, ledger, header, {});
        equal_source(1);
        prefill(1, {&anchor, 1});
        save(1, suffix_image);
        const auto next = tail_argmax(p.tail(1), device.stream);
        p.close(1);
        equal_source(0); // even the unwritten/provisional bytes of the source stay unchanged

        auto mismatch = header;
        ++mismatch.binding;
        const auto before = p.pool_snapshot();
        fail_h2d_bytes    = SIZE_MAX; // any destination H2D submission consumes this sentinel
        bool rejected     = false;
        try {
            p.stage_ram_restore(1, limit, ledger.size(), mismatch, bytes(source_image), page_groups,
                                device);
        } catch (const ninfer::runtime::CacheRestoreFailure&) { rejected = true; }
        require(rejected && fail_h2d_bytes == SIZE_MAX && !p.healthy(1) &&
                    p.pool_snapshot().entitled_pages == before.entitled_pages,
                "fingerprint mismatch touched the destination");
        fail_h2d_bytes = 0;
        p.stage_ram_restore(1, limit, ledger.size(), header, bytes(source_image), page_groups,
                            device);
        require(!p.continuation_ready(1), "RAM continuation published before its copy fence");
        device.synchronize_all();
        p.publish_continuation(1, header, ledger);
        equal_source(1);
        require(tail_argmax(p.tail(1), device.stream) == tail_argmax(p.tail(0), device.stream),
                "exact empty-suffix tail changed after restore");
        prefill(1, {&anchor, 1});
        save(1, scratch_image);
        require(std::ranges::equal(bytes(suffix_image), bytes(scratch_image)) &&
                    tail_argmax(p.tail(1), device.stream) == next,
                "strict suffix changed after RAM restore");
        p.close(1);
        // Independent cold computation at the same represented split for the ordinary route.
        // For DFlash the source is the uninterrupted verify path (not a new prefill replay).
        if (!dflash) {
            p.close(0);
            p.open(0, limit);
            prefill(0, ledger);
        }
        prefill(0, {&anchor, 1});
        save(0, scratch_image);
        require(std::ranges::equal(bytes(suffix_image), bytes(scratch_image)) &&
                    tail_argmax(p.tail(0), device.stream) == next,
                "byte state or next token changed vs the original numerical route");
        p.restore_resident(0, limit, ledger, header, checkpoint);
        save(0, scratch_image);
        require(std::ranges::equal(bytes(source_image), bytes(scratch_image)),
                "rewind did not install the saved fixed state");
        prefill(0, {&anchor, 1});
        save(0, scratch_image);
        require(std::ranges::equal(bytes(suffix_image), bytes(scratch_image)) &&
                    tail_argmax(p.tail(0), device.stream) == next,
                "rewind exposed an invalid partial index block or changed the suffix");
        p.close(0);
        std::cout << "continuation frontier=" << header.frontier
                  << " pending=" << header.draft_pending
                  << " exact state/page transport and suffix next=" << next << '\n';
    };
    for (int n : {3, 4, 5, 63, 64, 65}) run(n);
    if (dflash) run(q::kDflashWindow + 5);
}

void ring_wrap(q::Program& program, hipStream_t stream, const fs::path& root) {
    using Access    = q::ProgramParityAccess;
    constexpr int w = q::kDflashWidth;
    constexpr std::array<int, 4> history{0, 1, 0, 1};
    const std::array sequences{load_ids(root / "code.i32"), load_ids(root / "prose.i32")};
    const auto input = [&](int h, int pos) { return sequences[h][pos % sequences[h].size()]; };
    for (int lane = 0; lane < 4; ++lane) {
        program.open(lane, q::kDflashWindow + 64);
        std::vector<int> prefix(q::kDflashWindow + 2 * history[lane]);
        for (int pos = 0; pos < static_cast<int>(prefix.size()); ++pos)
            prefix[pos] = input(history[lane], pos);
        const int chunk = program.prefill_chunk_limit();
        for (int pos = 0; pos < static_cast<int>(prefix.size()); pos += chunk) {
            const auto part = std::span(prefix).subspan(
                pos, std::min(chunk, static_cast<int>(prefix.size()) - pos));
            static_cast<void>(program.prefill_chunk(lane, part));
        }
    }
    constexpr std::array<std::uint32_t, 4> discard{};
    constexpr std::array<std::uint32_t, 2> discard_next{};
    std::array<std::uint32_t, 4> partial{};
    std::array<int, 4> next{};
    ninfer::DeviceArena saved(3 * q::kDflashFeatures * sizeof(std::uint16_t));
    const std::array mirror_taps{saved.alloc(ninfer::DType::BF16, {q::kDflashFeatures, 1, 1}),
                                 saved.alloc(ninfer::DType::BF16, {q::kDflashFeatures, 2, 1})};
    for (int step = 0; step != 32; ++step) {
        std::array<q::SpecRow, 4> rows{};
        for (int lane = 0; lane < 4; ++lane)
            rows[lane] = {lane, tail_argmax(program.tail(lane), stream), w, {}};
        const auto attempt = program.speculate(rows);
        require(attempt.extents[0] == w - 1 && attempt.extents[1] == w - 1 &&
                    std::ranges::equal(attempt.verified_inputs.first(2 * w),
                                       attempt.verified_inputs.last(2 * w)),
                "ring wrap mirror lanes did not start with identical proposals");
        // Use unequal strict prefixes so confusing compact-lane ownership is observable.
        if (attempt.counts[0] > 1 && attempt.counts[1] > 2 && attempt.counts[2] > 1 &&
            attempt.counts[3] > 2) {
            partial = {1, 2, 1, 2};
            for (int row = 0; row < 4; ++row)
                next[row] = attempt.tokens[row * w + partial[row] - 1];
            require(next[0] == next[2] && next[1] == next[3], "ring wrap mirror anchors disagreed");
            for (int row : {2, 3}) {
                const auto tap = Access::verify_taps(program, row * w, partial[row]);
                HIP_CHECK(hipMemcpyAsync(mirror_taps[row - 2].data, tap.data, tap.bytes(),
                                         hipMemcpyDeviceToDevice, stream));
            }
            program.resolve_speculation(partial);
            break;
        }
        program.resolve_speculation(discard);
        for (int lane = 0; lane < 4; ++lane) {
            const int forced = input(history[lane], program.position(lane));
            static_cast<void>(program.prefill_chunk(lane, {&forced, 1}));
        }
    }
    require(partial[0] != 0, "ring wrap fixture found no unequal strict accepted prefixes");
    const ninfer::ops::SamplingConfig sampling{
        .temperature = 1.0F, .p_less = 1, .draft_temperature = 0.7F, .seed = 1729};
    // Run the negative control only on the mirror, leaving the actual lanes' next
    // round after K7 to be K0. Its exact anchors/frontiers are shared by both probes.
    const std::array controls{q::SpecRow{3, next[3], w, sampling},
                              q::SpecRow{2, next[2], w, sampling}};
    for (int lane : {2, 3}) Access::set_pending_taps(program, lane, 0);
    const auto stale = program.speculate(controls);
    const std::vector stale_q(stale.proposal_q.begin(), stale.proposal_q.end());
    program.resolve_speculation(discard_next);
    for (int lane : {2, 3})
        Access::append_control_taps(program, mirror_taps[lane - 2], lane,
                                    program.position(lane) - partial[lane]);
    const auto control  = program.speculate(controls);
    const auto q_stride = control.proposal_q.size() / 2;
    require(q_stride == (w - 1) * 16, "ring control needs positive extents");
    float stale_delta = std::numeric_limits<float>::infinity();
    for (int row = 0; row < 2; ++row) {
        float row_delta = 0;
        for (std::size_t j = 0; j < q_stride; ++j)
            row_delta = std::max(row_delta, std::abs(control.proposal_q[row * q_stride + j] -
                                                     stale_q[row * q_stride + j]));
        stale_delta = std::min(stale_delta, row_delta);
    }
    require(stale_delta > 1e-5F, "ring wrap fixture is insensitive to an omitted append");
    program.resolve_speculation(discard_next);

    // K0 must consume both unequal prefixes and save its own tap. The actual lanes
    // enter out of lane order, so compact rows cannot stand in for lane-owned taps.
    const std::array roots{q::SpecRow{1, next[1], 1, sampling}, q::SpecRow{0, next[0], 1, sampling},
                           q::SpecRow{3, next[3], 1, sampling},
                           q::SpecRow{2, next[2], 1, sampling}};
    const auto root_only = program.speculate(roots);
    require(root_only.width == 1 && root_only.tokens[0] == root_only.tokens[2] &&
                root_only.tokens[1] == root_only.tokens[3],
            "K0 mirror transition diverged");
    const std::array<int, 4> after_root{root_only.tokens[0], root_only.tokens[1],
                                        root_only.tokens[2], root_only.tokens[3]};
    require(root_only.append_width == 2, "K0 did not enter with the unequal K7 commits pending");
    for (int row : {2, 3}) {
        const int lane = roots[row].lane;
        Access::append_control_taps(program, Access::verify_taps(program, row, 1), lane,
                                    program.position(lane));
    }
    constexpr std::array<std::uint32_t, 4> commit_root{1, 1, 1, 1};
    program.resolve_speculation(commit_root);
    for (int lane : {2, 3}) Access::set_pending_taps(program, lane, 0);
    const std::array reentry{
        q::SpecRow{1, after_root[0], w, sampling}, q::SpecRow{0, after_root[1], w, sampling},
        q::SpecRow{3, after_root[2], w, sampling}, q::SpecRow{2, after_root[3], w, sampling}};
    const auto resumed = program.speculate(reentry);
    require(resumed.width == w && std::ranges::equal(resumed.verified_inputs.first(2 * w),
                                                     resumed.verified_inputs.last(2 * w)),
            "K7 after K0 changed mirror proposal IDs");
    float max_delta = 0;
    for (std::size_t i = 0; i < 2 * q_stride; ++i)
        max_delta = std::max(
            max_delta, std::abs(resumed.proposal_q[i] - resumed.proposal_q[i + 2 * q_stride]));
    require(max_delta < 1e-5F, "K7 after K0 lost a committed tap");
    const std::vector ids_after_root(resumed.verified_inputs.begin(),
                                     resumed.verified_inputs.end());
    const std::vector q_after_root(resumed.proposal_q.begin(), resumed.proposal_q.end());
    program.resolve_speculation(discard);
    const auto retry = program.speculate(reentry);
    require(std::ranges::equal(retry.verified_inputs, ids_after_root) &&
                std::ranges::equal(retry.proposal_q, q_after_root),
            "discard changed the wrapped ring's positive-extent retry");
    program.resolve_speculation(discard);
    std::cout << "wrapped ring K7->K0->K7 frontiers=" << program.position(0) << ','
              << program.position(1)
              << " commits=1,2 extents=7,7 proposal_q_max_delta=" << max_delta
              << " stale_min_row_max_delta=" << stale_delta << '\n';
    for (int lane = 0; lane < 4; ++lane) program.close(lane);
}

void verify_floor(q::Program& program, hipStream_t stream, const fs::path& root,
                  const fs::path& out, int w, bool packed) {
    fs::create_directories(out);
    const std::array inputs{load_ids(root / "prose.i32"), load_ids(root / "code.i32"),
                            load_ids(root / "chat.i32")};
    for (int panel = 0; panel < 3; ++panel) {
        const std::string tag = "w" + std::to_string(w) + "-p" + std::to_string(panel);
        const auto file       = out / (tag + ".i32");
        const auto prefix     = [&](int row) {
            return std::span(inputs[(panel + row) % inputs.size()])
                .first(63 + 64 * panel + row * 31);
        };
        const auto start = [&](int lane, int row) {
            program.open(lane, 384);
            return program.prefill_chunk(lane, prefix(row));
        };
        if (packed) {
            // The verifier's actual pending draft chain is the teacher-forced input to
            // the independent ordinary runs, including columns beyond its greedy walk.
            std::array<q::SpecRow, 2> rows{};
            for (int row = 0; row < 2; ++row)
                rows[row] = {1 - row,
                             tail_argmax(start(1 - row, row), stream),
                             static_cast<std::uint32_t>(w),
                             {}};
            const auto result = program.speculate(rows);
            require(std::ranges::all_of(result.errors, [](const auto& e) { return !e; }) &&
                        std::ranges::all_of(result.extents,
                                            [&](int extent) { return extent == w - 1; }),
                    "packed floor fixture did not verify every column");
            std::ofstream forced(file, std::ios::binary);
            forced.exceptions(std::ios::badbit | std::ios::failbit);
            forced.write(reinterpret_cast<const char*>(result.verified_inputs.data()),
                         result.verified_inputs.size_bytes());
            Dump dump(out / (tag + "-packed.bf16"));
            dump.append(q::ProgramParityAccess::verify_logits(program, w, 2), stream);
            program.resolve_speculation(std::array<std::uint32_t, 2>{});
            for (const auto& row : rows) program.close(row.lane);
        } else {
            const auto ids = load_ids(file);
            require(ids.size() == static_cast<std::size_t>(2 * w), "bad verify fixture extent");
            Dump serial(out / (tag + "-serial.bf16")), floor(out / (tag + "-floor.bf16")),
                prefill(out / (tag + "-prefill.bf16"));
            for (int row = 0; row < 2; ++row) {
                const auto chain = std::span(ids).subspan(row * w, w);
                static_cast<void>(start(0, row));
                const auto step = [&](int lane, int token) {
                    const q::DecodeRow entry{lane, token};
                    const auto result = program.decode({&entry, 1});
                    check_rows(result, 1);
                    return result.logits;
                };
                for (int token : chain) serial.append(step(0, token), stream);
                program.close(0);
                // B=W independent width-one checkpoints with the same per-column
                // history as the serial oracle, then one wider ordinary graph.
                std::vector<q::DecodeRow> columns;
                for (int col = 0; col < w; ++col) {
                    const int lane = w - 1 - col;
                    static_cast<void>(start(lane, row));
                    for (int token : chain.first(col)) (void)step(lane, token);
                    columns.push_back({lane, chain[col]});
                }
                const auto compact = program.decode(columns);
                check_rows(compact, w);
                floor.append(compact.logits, stream);
                for (const auto& col : columns) program.close(col.lane);
                // Measure the other ordinary arithmetic profile on the same represented
                // prefix and chain: A16 prefill exposes all W head columns through score.
                static_cast<void>(start(0, row));
                std::vector with_label(chain.begin(), chain.end());
                with_label.push_back(0); // only needed to request the final scoring column
                const q::PrefillTrace trace{
                    .logits = [&](const Tensor& logits, int, hipStream_t s) {
                        prefill.append(logits, s);
                    }};
                q::ProgramParityAccess::score_a16(program, 0, with_label, trace);
                program.close(0);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        const bool sizing       = mode == "size" || mode == "size-required" || mode == "size-plan";
        const bool fold         = mode == "fold-eager" || mode == "fold-dflash";
        const bool verify       = mode == "verify-packed" || mode == "verify-floor";
        const bool continuation = mode == "continuation" || mode == "continuation-dflash";
        const bool retrieval    = mode == "retrieval";
        const bool forced       = mode == "decode-forced" || retrieval;
        const bool sweep        = mode == "bench-sweep";
        const bool time         = mode == "lanes-time";
        const bool trace        = mode == "lanes-trace";
        const int expected =
            mode == "size-plan"                             ? 9
            : mode == "size-required"                       ? 8
            : time                                          ? 14
            : trace                                         ? 10
            : sweep                                         ? 8
            : mode == "bench" || sizing || verify || forced ? 7
            : mode == "teacher" || mode == "teacher-tq" || mode == "compact" || fold || continuation
                ? 6
            : mode == "tap-gate" || mode == "ring-wrap" ? 5
                                                        : 4;
        if (argc < expected || argc > expected + (mode == "size" ? 2 : 0) ||
            (!sizing && mode != "bench" && mode != "teacher" && mode != "teacher-tq" &&
             mode != "compact" && mode != "generate" && mode != "tap-gate" && mode != "ring-wrap" &&
             !verify && !fold && !continuation && !forced && !sweep && !time && !trace)) {
            std::cerr
                << "Usage: ninfer_qwen4_decode_qual MODE ARTIFACT TABLE [args]\n"
                   "  teacher|teacher-tq|compact: TOKENS.i32 OUT_DIR\n"
                   "  bench: PREFIX.i32 HELD_OUT.i32 LANES\n"
                   "  bench-sweep: PREFIX.i32 HELD_OUT.i32 LANES LENGTHS_CSV\n"
                   "  retrieval: TOKENS.i32 OUT_DIR PREFILL_TOKENS\n"
                   "  decode-forced: TOKENS.i32 OUT_DIR SEQUENCES\n"
                   "  lanes-trace: TOKENS.i32 OUT_DIR LANES PROMPT ROUNDS RESIDENT_EXPERT_MiB\n"
                   "  lanes-time: TOKENS.i32 OUT_DIR LANES PROMPT ROUNDS WARMUP K fixed|published "
                   "TEMPERATURE SEED\n"
                   "  generate: no args\n"
                   "  fold-eager|fold-dflash: TOKENS.i32 OUT_DIR\n"
                   "  tap-gate|ring-wrap: INPUT_DIR\n"
                   "  continuation|continuation-dflash: TOKENS.i32 nvfp4|tq\n"
                   "  verify-packed|verify-floor: INPUT_DIR OUT_DIR WIDTH\n"
                   "  size: CONTEXT LANES CHUNK [KV_TOKENS [EXPERT_CAP_MiB]]\n"
                   "  size-required: CONTEXT LANES CHUNK HEADROOM_MiB\n"
                   "  size-plan: CONTEXT LANES CHUNK RAM_MiB NGRAM_MiB (companion; reserve disk)\n";
            return 2;
        }
        q::ProgramOptions options;
        std::vector<int> lengths;
        std::vector<int> panel;
        std::optional<LanePanel> lane_config;
        int sequences = 1, split = 1;
        if (mode == "teacher-tq") options.codec = ninfer::KvCacheFormat::TqK4V3;
        const int width = verify ? std::stoi(argv[6]) : 0;
        if (verify) {
            require(width >= 2 && width <= q::kDflashWidth, "verify width must be 2..8");
            options.context_tokens = 384;
            options.prefill_chunk  = 256;
            options.lanes          = mode == "verify-packed" ? 2 : width;
            if (mode == "verify-packed") options.draft_tokens = width - 1;
        } else if (continuation) {
            const bool dflash            = mode == "continuation-dflash";
            const std::string_view codec = argv[5];
            require(codec == "nvfp4" || codec == "tq", "invalid continuation codec");
            if (codec == "tq") options.codec = ninfer::KvCacheFormat::TqK4V3;
            options.context_tokens  = dflash ? q::kDflashWindow + 64 : 128;
            options.prefill_chunk   = dflash ? 512 : 128;
            options.lanes           = 2;
            options.retain_prefixes = true;
            if (dflash) {
                options.draft_tokens   = 7;
                options.adaptive_draft = true;
            }
        } else if (mode == "ring-wrap") {
            options.context_tokens  = q::kDflashWindow + 64;
            options.prefill_chunk   = 1024;
            options.lanes           = 4;
            options.draft_tokens    = 7;
            options.speculation_log = "capture-proposal-q"; // Program-only flag; opens no file
        } else if (mode == "tap-gate" || fold) {
            options.context_tokens = mode == "tap-gate" ? 512 : 128;
            options.prefill_chunk  = options.context_tokens;
            if (mode != "fold-eager") options.draft_tokens = 7;
        } else if (mode == "teacher" || mode == "teacher-tq" || mode == "compact" ||
                   mode == "generate") {
            options.context_tokens = options.prefill_chunk = 128;
            options.lanes                                  = mode == "compact" ? 12 : 1;
            options.prefill_activation                     = ninfer::ops::MoeActivationProfile::A16;
        } else if (mode == "bench" || sweep) {
            options.lanes = std::stoi(argv[6]);
            require(options.lanes >= 1 && options.lanes <= q::kMaxLanes,
                    "invalid sweep lane count");
            if (sweep) {
                std::istringstream list(argv[7]);
                for (std::string cell; std::getline(list, cell, ',');) {
                    const auto n = std::stoi(cell);
                    require(n >= 1 && n <= q::kMaxContext - 64, "invalid sweep prompt length");
                    lengths.push_back(n);
                }
                require(!lengths.empty(), "empty prompt length sweep");
            } else
                lengths.push_back(4096);
            const auto longest     = std::ranges::max(lengths);
            options.context_tokens = longest + 64;
            options.prefill_chunk  = sweep ? 2048 : 4096;
            if (sweep) options.prefill_activation = ninfer::ops::MoeActivationProfile::A16;
        } else if (forced) {
            panel = load_ids(argv[4]);
            if (retrieval)
                split = std::stoi(argv[6]);
            else
                sequences = std::stoi(argv[6]);
            require(sequences >= 1 && panel.size() % sequences == 0 && split >= 1 &&
                        static_cast<std::size_t>(split) < panel.size() / sequences,
                    "invalid forced panel dimensions");
            options.context_tokens     = static_cast<int>(panel.size() / sequences);
            options.kv_capacity_tokens = options.context_tokens;
            options.prefill_chunk      = retrieval ? 2048 : 1;
            options.prefill_activation = ninfer::ops::MoeActivationProfile::A16;
        } else if (time || trace) {
            panel = load_ids(argv[4]);
            LanePanel cfg{argv[5], std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8])};
            require(cfg.lanes >= 1 && cfg.lanes <= q::kMaxLanes && cfg.prompt > 0 &&
                        cfg.rounds > 0 && cfg.prompt < q::kMaxContext &&
                        cfg.rounds < q::kMaxContext,
                    "invalid lane panel extent");
            if (time) {
                cfg.warmup                     = std::stoi(argv[9]);
                cfg.k                          = std::stoi(argv[10]);
                const std::string_view publish = argv[11];
                require(publish == "fixed" || publish == "published",
                        "invalid lanes-time publication mode");
                cfg.published   = publish == "published";
                cfg.temperature = std::stof(argv[12]);
                cfg.seed        = std::stoull(argv[13]);
                require(cfg.warmup >= 0 && cfg.warmup < cfg.rounds && cfg.k >= 0 &&
                            cfg.k <= q::kDflashMaxK && cfg.temperature >= 0 &&
                            cfg.temperature <= 2 && cfg.seed <= UINT64_MAX - (cfg.lanes - 1),
                        "invalid warmup, K, temperature or seed");
                options.draft_tokens         = cfg.k;
                options.measure_round_device = true;
            } else {
                const auto cap_mib = std::stoull(argv[9]);
                require(cap_mib >= 1 && cap_mib < (q::kExpertBankBytes >> 20),
                        "invalid resident expert cap");
                options.diagnostic_expert_cap_bytes = cap_mib << 20;
                const auto dir                      = cfg.out.parent_path();
                require(dir.empty() || fs::exists(dir), "route profile stem parent must exist");
                options.expert_route_profile = cfg.out;
            }
            require(
                cfg.reservation() <= q::kMaxContext &&
                    panel.size() >=
                        std::uint64_t(cfg.lanes) * (cfg.prompt + (cfg.published ? 0 : cfg.rounds)),
                "lane panel does not cover all prompt and anchor IDs or exceeds native context");
            options.lanes          = cfg.lanes;
            options.context_tokens = cfg.reservation();
            options.kv_capacity_tokens =
                static_cast<int>(ninfer::pages_for_tokens(cfg.reservation())) *
                ninfer::kPagedKVPageSize * cfg.lanes;
            options.prefill_chunk      = std::min(cfg.prompt, 2048);
            options.prefill_activation = ninfer::ops::MoeActivationProfile::A16;
            lane_config                = cfg;
        } else {
            options.context_tokens = std::stoi(argv[4]);
            options.lanes          = std::stoi(argv[5]);
            options.prefill_chunk  = std::stoi(argv[6]);
            if (mode == "size-required")
                options.headroom_bytes = std::stoull(argv[7]) << 20;
            else if (mode == "size-plan") {
                options.draft_tokens         = 7;
                options.reserve_kv_ram_bytes = std::stoull(argv[7]) << 20;
                options.disk_capacity = 1ULL
                                        << 30; // reserve the startup transport; no store is opened
                options.ngram_ram_bytes = std::stoull(argv[8]) << 20;
            } else {
                if (argc > 7) options.kv_capacity_tokens = std::stoi(argv[7]);
                if (argc > 8) options.diagnostic_expert_cap_bytes = std::stoull(argv[8]) << 20;
            }
        }
        ninfer::DeviceContext device;
        const ninfer::artifact::Reader reader(argv[2]);
        const leaf::LoadedModel model(reader, device, nullptr, options.draft_tokens.has_value());
        q::Program program(device, model.view(), q::ExpertRecordSource(model.expert_records()),
                           leaf::kExpertRouteCounts, model.ngram_constants(), argv[3], options);
        report(program, device);
        if (sizing) {
            program.open(0, 1);
            if (options.draft_tokens) {
                const std::array rows{q::SpecRow{0, 1000, 1, {}}};
                const auto result = program.speculate(rows);
                if (result.counts.front() != 1) throw std::runtime_error("sizing verify failed");
                constexpr std::array<std::uint32_t, 1> accept{1};
                program.resolve_speculation(accept);
            } else {
                const q::DecodeRow row{0, 1000};
                check_rows(program.decode({&row, 1}), 1);
            }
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
        if (!lengths.empty()) {
            const auto prompts         = load_ids(argv[4]);
            const auto held_out        = load_ids(argv[5]);
            constexpr int bench_rounds = 52;
            require(held_out.size() >= lengths.size() * bench_rounds * options.lanes,
                    "bench-sweep needs separate held-out IDs for each length and lane");
            for (std::size_t i = 0; i < lengths.size(); ++i) {
                bench(program, device, options.lanes, prompts,
                      std::span(held_out).subspan(i * bench_rounds * options.lanes), lengths[i]);
            }
        }
        if (forced)
            forced_panel(program, device.stream, panel, argv[5], sequences, split, retrieval);
        if (trace) lanes_trace(program, *lane_config, panel);
        if (time) lanes_time(program, device, *lane_config, panel);
        if (mode == "generate")
            generate(program, q3::make_frontend(model.frontend_resources(), false), device);
        if (mode == "tap-gate") tap_gate(program, device.stream, argv[4]);
        if (fold)
            fold_state(program, device.stream, load_ids(argv[4]), argv[5], mode == "fold-dflash");
        if (mode == "ring-wrap") ring_wrap(program, device.stream, argv[4]);
        if (continuation)
            continuation_parity(program, device, argv[4], mode == "continuation-dflash");
        if (verify)
            verify_floor(program, device.stream, argv[4], argv[5], width, mode == "verify-packed");
    } catch (const q::AutomaticCapacityError& e) {
        std::cerr << "Qwen4 decode qual: " << e.what() << '\n';
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "Qwen4 decode qual: " << e.what() << '\n';
        return 1;
    }
}
