#include "targets/qwen4/impl/runtime/forward.h"

#include "core/device.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

namespace q = ninfer::targets::qwen4;
namespace leaf = ninfer::targets::qwen4_35b_a3b;
namespace fs = std::filesystem;
using ninfer::Tensor;
constexpr auto kTaps = std::to_array<std::string_view>(
    {"residual_l0", "residual_l1", "residual_l2", "hc_after_ple_l1"});
constexpr auto kSplits = std::to_array<int>({1, 64, 4096});

std::vector<std::int32_t> read_ids(const fs::path& file) {
    const auto bytes = fs::file_size(file);
    if (bytes == 0 || bytes % sizeof(std::int32_t) != 0 ||
        bytes / sizeof(std::int32_t) > q::kMaxPrefillChunk) {
        throw std::invalid_argument("expected 1..16384 little-endian I32 tokens: " + file.string());
    }
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<std::int32_t> ids(bytes / sizeof(std::int32_t));
    in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(bytes));
    return ids;
}

void write_i32(const fs::path& path, std::span<const std::int32_t> values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size_bytes()));
    file.close();
}

void dump(q::Forward& forward, ninfer::PinnedHostBuffer& staging, const fs::path& out,
          std::span<const std::int32_t> tokens, bool split) {
    fs::create_directories(out);
    forward.reset();
    std::array<std::ofstream, kTaps.size()> files;
    write_i32(out / "tokens.i32", tokens);
    for (std::size_t i = 0; i < files.size(); ++i) {
        files[i].exceptions(std::ios::failbit | std::ios::badbit);
        files[i].open(out / (std::string(kTaps[i]) + ".bf16"), std::ios::binary);
    }
    const auto stride = staging.size() / kTaps.size();
    auto* buffer = static_cast<std::byte*>(staging.data());
    const auto capture = [&](std::size_t tap, const Tensor& x, hipStream_t stream) {
        if (x.bytes() > stride) throw std::logic_error("trace exceeds readback staging");
        HIP_CHECK(hipMemcpyAsync(buffer + tap * stride, x.data, x.bytes(), hipMemcpyDeviceToHost,
                                 stream));
    };
    const q::PrefillTrace trace{
        .after_layer = [&](int layer, const Tensor& x, int, hipStream_t stream) {
            capture(static_cast<std::size_t>(layer), x, stream);
        },
        .after_ple = [&](const Tensor& x, int, hipStream_t stream) { capture(3, x, stream); }};
    std::vector<std::int32_t> ends;
    int position = 0;
    const auto run_to = [&](int end) {
        const auto chunk = tokens.subspan(static_cast<std::size_t>(position),
                                          static_cast<std::size_t>(end - position));
        forward.trace_step(chunk, trace);
        const auto bytes = Tensor(nullptr, ninfer::DType::BF16,
                                  {q::kHidden, ninfer::ops::kHyperConnectionStreams,
                                   end - position}).bytes();
        for (std::size_t tap = 0; tap < files.size(); ++tap) {
            files[tap].write(reinterpret_cast<const char*>(buffer + tap * stride),
                             static_cast<std::streamsize>(bytes));
        }
        position = end;
        ends.push_back(end);
    };
    const auto total = static_cast<int>(tokens.size());
    if (split) {
        for (const auto end : kSplits) {
            if (end < total) run_to(end);
        }
    }
    run_to(total);
    for (auto& file : files) file.close();
    write_i32(out / "chunks.i32", ends);
}

} // namespace

int main(int argc, char** argv) {
    static_assert(std::endian::native == std::endian::little);
    try {
        const bool a8 = argc > 1 && std::string_view(argv[1]) == "--a8";
        const int first = a8 ? 2 : 1;
        if (argc < first + 4 || (argc - first) % 2 != 0) {
            std::cerr << "Usage: ninfer_qwen4_prefill_dump [--a8] ARTIFACT NGRAM_TABLE "
                         "TOKENS.i32 OUT_DIR [TOKENS.i32 OUT_DIR ...]\n";
            return 2;
        }
        std::vector<std::vector<std::int32_t>> panels;
        int max_tokens = 0;
        for (int i = first + 2; i < argc; i += 2) {
            auto& ids = panels.emplace_back(read_ids(argv[i]));
            max_tokens = std::max(max_tokens, static_cast<int>(ids.size()));
        }
        ninfer::DeviceContext device;
        const ninfer::artifact::Reader reader(argv[first]);
        const leaf::LoadedModel model(reader, device);
        q::NgramTable table({.path = argv[first + 1]}, model.ngram_constants());
        q::State state(max_tokens, ninfer::KvCacheFormat::Nvfp4, device.stream,
                       q::State::Mode::TraceFirstThree);
        q::ResidentExperts experts(device);
        using ninfer::ops::MoeActivationProfile;
        q::Forward forward(model.view(), experts, table, state, max_tokens,
                           a8 ? MoeActivationProfile::A8 : MoeActivationProfile::A16);
        ninfer::PinnedHostBuffer staging(kTaps.size() * sizeof(std::uint16_t) *
                                         static_cast<std::size_t>(max_tokens) * q::kPleChannels);
        // Forward may bind addresses early but must reject execution without advancing its lane.
        bool blocked = false;
        try {
            forward.trace_step(std::span(panels.front()).first(1), {});
        } catch (const std::logic_error&) {
            blocked = true;
        }
        if (!blocked || state.position() != 0) {
            throw std::runtime_error("unplaced Forward did not reject before advancing the lane");
        }
        // Measure placement after the arenas and transfer frames are already allocated.
        const auto plan = experts.place(q::ExpertRecordSource(model.expert_records()), {});
        std::cout << "resident bytes=" << plan.resident_bytes << " tail bytes=" << plan.tail_bytes
                  << std::endl;
        for (std::size_t i = 0; i < panels.size(); ++i) {
            const fs::path out = argv[static_cast<std::size_t>(first + 3) + 2 * i];
            dump(forward, staging, out / "one", panels[i], false);
            dump(forward, staging, out / "split", panels[i], true);
            std::ofstream profile(out / "activation.txt");
            profile.exceptions(std::ios::failbit | std::ios::badbit);
            profile << (a8 ? "a8" : "a16") << '\n';
            profile.close();
            std::cout << out << ": " << panels[i].size() << " tokens, one-shot and split\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Qwen4 prefill dump: " << e.what() << '\n';
        return 1;
    }
}
