/* SPDX-License-Identifier: GPL-3.0-or-later */
// Same-resident-state loss/backward boundary diagnostic. STAGING TOOL, not a
// central test, not a production route change, not an acceptance gate.
//
// One 17x15 forward on the consumed masked-CLI request's exact seed / camera /
// RGB / ROI / mask / background. Nine Operations::masked_loss calls on that
// unchanged resident state (None, AlphaConsistent alpha_weight=0, Segment
// opacity_scale=0; three repeats each), capturing the exact scalar and all
// HWC4 image-gradient words. Then three Operations::backward calls with ONE
// fixed image adjoint, capturing the cleared/recomputed xy/cov/RGB and the raw
// parameter gradients. No optimizer, no training iteration, no checkpoint, no
// file writes other than the report. Every comparison is bitwise; signed zeros
// are classified, never discarded; no tolerance is applied or proposed.
#include "training/vulkan/operations.hpp"
#include "build_identity.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace lfs::training::vulkan;
namespace bridge = masked_image_bridge;
namespace photo = masked_photometric;
using nlohmann::json;
using Words = std::vector<uint32_t>;

std::vector<char> read_bytes(const std::filesystem::path& p, size_t limit = 8u * 1024 * 1024) {
    if (!p.is_absolute() || !std::filesystem::is_regular_file(std::filesystem::symlink_status(p)))
        throw std::runtime_error("Input must be an absolute regular file: " + p.string());
    std::ifstream f(p, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f || data.size() > limit) throw std::runtime_error("Unreadable or oversized input: " + p.string());
    return data;
}
std::vector<float> floats_of(const std::vector<char>& bytes) {
    if (bytes.size() % 4) throw std::runtime_error("Float payload not a multiple of 4 bytes");
    std::vector<float> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}
Words words_of(const std::vector<float>& v) {
    Words w;
    w.reserve(v.size());
    for (float x : v) w.push_back(std::bit_cast<uint32_t>(x));
    return w;
}
Words read_words(Session& s, const Buffer<float>& b) { return words_of(s.read(b)); }
uint64_t fnv1a(const Words& w) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t x : w) for (int i = 0; i < 4; ++i) { h ^= (x >> (8 * i)) & 255u; h *= 1099511628211ull; }
    return h;
}
bool is_zero(uint32_t w) { return (w & 0x7fffffffu) == 0; }
// Bitwise comparison record. "signed_zero_only" means every differing word
// pair is (+0,-0) or (-0,+0); it is reported, not excused.
json compare(const Words& a, const Words& b) {
    json diff = json::array();
    size_t differing = 0, signed_zero = 0;
    double max_abs = 0;
    bool finite = true;
    if (a.size() != b.size()) return {{"extent_mismatch", true}, {"a", a.size()}, {"b", b.size()}};
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        ++differing;
        const float x = std::bit_cast<float>(a[i]), y = std::bit_cast<float>(b[i]);
        const bool sz = is_zero(a[i]) && is_zero(b[i]);
        if (sz) ++signed_zero;
        if (!std::isfinite(x) || !std::isfinite(y)) finite = false;
        else max_abs = std::max(max_abs, double(std::fabs(double(x) - double(y))));
        if (diff.size() < 64) diff.push_back({{"index", i}, {"a", a[i]}, {"b", b[i]}, {"signed_zero_pair", sz}});
    }
    return {{"words", a.size()}, {"differing", differing}, {"signed_zero_pairs", signed_zero},
            {"signed_zero_only", differing > 0 && signed_zero == differing}, {"all_finite", finite},
            {"max_abs_difference", max_abs}, {"first_differences", diff}};
}
struct Route {
    std::string name;
    mask::Mode mode;
    mask::Parameters auxiliary;
    std::string dir;
    bool has_mask;
};
} // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        const std::set<std::string> allowed{"--inputs", "--report", "--budget-mib"};
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            if (!allowed.contains(k) || args.contains(k) || i + 1 >= argc) throw std::runtime_error("Unknown/duplicate/missing argument " + k);
            args[k] = argv[++i];
        }
        const std::filesystem::path inputs = args.at("--inputs");
        const std::filesystem::path report = args.at("--report");
        if (!inputs.is_absolute() || !report.is_absolute() || std::filesystem::exists(report)) throw std::runtime_error("Absolute inputs dir and fresh absolute report path required");
        const size_t budget = std::stoul(args.count("--budget-mib") ? args.at("--budget-mib") : "256") * size_t(1024) * 1024;
        const auto t0 = std::chrono::steady_clock::now();

        // Exact consumed-request inputs. The three routes' 0.rgb32 / 0.roi are
        // loaded from their own case directories and compared bitwise.
        const std::vector<Route> routes{
            {"none", mask::Mode::None, {2.0f, 1.0f, 10.0f}, "gpu-none-float32", false},
            {"alpha-consistent-weight-0", mask::Mode::AlphaConsistent, {2.0f, 1.0f, 0.0f}, "gpu-zero-alpha", true},
            {"segment-opacity-scale-0", mask::Mode::Segment, {2.0f, 0.0f, 10.0f}, "gpu-zero-opacity", true}};
        json in;
        std::map<std::string, std::vector<float>> rgb, roi, msk;
        for (const auto& r : routes) {
            rgb[r.name] = floats_of(read_bytes(inputs / r.dir / "0.rgb32"));
            roi[r.name] = floats_of(read_bytes(inputs / r.dir / "0.roi"));
            if (r.has_mask) msk[r.name] = floats_of(read_bytes(inputs / r.dir / "0.mask"));
            in[r.name] = {{"rgb32_words", rgb[r.name].size()}, {"roi_words", roi[r.name].size()}, {"mask_words", r.has_mask ? msk[r.name].size() : 0},
                          {"rgb32_fnv1a64", fnv1a(words_of(rgb[r.name]))}, {"roi_fnv1a64", fnv1a(words_of(roi[r.name]))},
                          {"mask_fnv1a64", r.has_mask ? fnv1a(words_of(msk[r.name])) : 0}};
        }
        const bool same_rgb = words_of(rgb["none"]) == words_of(rgb["alpha-consistent-weight-0"]) && words_of(rgb["none"]) == words_of(rgb["segment-opacity-scale-0"]);
        const bool same_roi = words_of(roi["none"]) == words_of(roi["alpha-consistent-weight-0"]) && words_of(roi["none"]) == words_of(roi["segment-opacity-scale-0"]);
        const bool same_mask = words_of(msk["alpha-consistent-weight-0"]) == words_of(msk["segment-opacity-scale-0"]);
        const auto dataset = json::parse(read_bytes(inputs / "gpu-none-float32/dataset.json"));
        const auto& frame = dataset.at("frames").at(0);
        const auto& cam = frame.at("camera");
        const unsigned width = cam.at("width"), height = cam.at("height");
        if (width != 17 || height != 15 || frame.at("split") != "train") throw std::runtime_error("Expected the 17x15 training frame first");
        if (rgb["none"].size() != 3u * width * height || roi["none"].size() != width * height) throw std::runtime_error("RGB/ROI extent mismatch");
        lfs::mac_preview::Camera::Reference ref;
        ref.width = width; ref.height = height;
        ref.fx = cam.at("fx"); ref.fy = cam.at("fy"); ref.cx = cam.at("cx"); ref.cy = cam.at("cy");
        ref.world_to_camera = cam.at("world_to_camera").get<std::array<float, 16>>();
        lfs::mac_preview::Camera camera;
        camera.set_reference(ref);
        // CLI parses "--mask-background 0.03,0.07,0.11" through its number()
        // helper; both decimal->double->float and decimal->float agree for
        // these literals (checked by the runner) so the float literals are exact.
        const std::vector<float> background{0.03f, 0.07f, 0.11f};

        Session s(lfs::mac_preview::find_shaders({}), budget);
        Operations op(s);
        const auto scene = lfs::mac_preview::read_ply(inputs / "seed.ply");
        if (scene.size() != 1) throw std::runtime_error("Expected the one-Gaussian seed");
        s.load(scene);
        op.initialize_moments();
        const auto n = s.scene.num_splats;

        auto& target = s.buffers["diag_target"];
        auto& bg = s.buffers["diag_background"];
        s.upload(target, rgb["none"]);
        s.upload(bg, background);
        std::map<std::string, Buffer<float>*> roi_buffers, mask_buffers;
        for (const auto& r : routes) {
            roi_buffers[r.name] = &s.buffers["diag_roi_" + r.name];
            s.upload(*roi_buffers[r.name], roi[r.name]);
            if (r.has_mask) { mask_buffers[r.name] = &s.buffers["diag_mask_" + r.name]; s.upload(*mask_buffers[r.name], msk[r.name]); }
        }

        // ONE forward. Never repeated below.
        const auto u = s.forward(camera, width, height);
        const auto state_words = read_words(s, s.scene.pixel_state);
        const photo::Shape shape{height, width};
        const mask::Shape plane_shape{height, width};

        json loss_calls = json::array();
        std::map<std::string, std::vector<Words>> grads, scalars;
        for (const auto& r : routes) {
            for (int repeat = 1; repeat <= 3; ++repeat) {
                const mask::Plane roi_plane{*roi_buffers[r.name], plane_shape};
                std::optional<mask::Plane> mask_plane;
                if (r.has_mask) mask_plane.emplace(mask::Plane{*mask_buffers[r.name], plane_shape, mask::DType::Float32});
                MaskedLossRequest request{{s.scene.pixel_state, shape, bridge::StateLayout::HWCAccumRGBRemainingT, bridge::StateExtent::RendererActivePrefix},
                                          {target, shape, mask::DType::Float32, photo::Layout::HWC},
                                          {bg}, r.mode, mask_plane ? &*mask_plane : nullptr, &roi_plane, r.auxiliary, {0.0f}};
                auto& loss = op.masked_loss(request);
                const auto scalar = read_words(s, loss);
                const auto gradient = read_words(s, s.buffers.at("image_gradient"));
                const auto state_after = read_words(s, s.scene.pixel_state);
                if (scalar.size() < 1 || gradient.size() != 4u * width * height) throw std::runtime_error("Published extents unexpected");
                scalars[r.name].push_back({scalar[0]});
                grads[r.name].push_back(gradient);
                loss_calls.push_back({{"route", r.name}, {"repeat", repeat}, {"loss_bits", scalar[0]}, {"loss_value", std::bit_cast<float>(scalar[0])},
                                      {"image_gradient_fnv1a64", fnv1a(gradient)}, {"image_gradient_words", gradient},
                                      {"resident_state_unchanged", state_after == state_words}});
            }
        }
        json route_repeat = json::object(), cross_route = json::object();
        for (const auto& r : routes) {
            route_repeat[r.name] = {{"scalar_1_vs_2", compare(scalars[r.name][0], scalars[r.name][1])}, {"scalar_1_vs_3", compare(scalars[r.name][0], scalars[r.name][2])},
                                    {"gradient_1_vs_2", compare(grads[r.name][0], grads[r.name][1])}, {"gradient_1_vs_3", compare(grads[r.name][0], grads[r.name][2])}};
            if (r.name != "none")
                cross_route[r.name + "_vs_none"] = {{"scalar_repeat_1", compare(scalars["none"][0], scalars[r.name][0])}, {"gradient_repeat_1", compare(grads["none"][0], grads[r.name][0])},
                                                     {"scalar_repeat_2", compare(scalars["none"][1], scalars[r.name][1])}, {"gradient_repeat_2", compare(grads["none"][1], grads[r.name][1])},
                                                     {"scalar_repeat_3", compare(scalars["none"][2], scalars[r.name][2])}, {"gradient_repeat_3", compare(grads["none"][2], grads[r.name][2])}};
        }

        // Three backward calls with ONE fixed adjoint (the first None gradient).
        std::vector<float> adjoint;
        for (uint32_t w : grads["none"][0]) adjoint.push_back(std::bit_cast<float>(w));
        const std::vector<std::string> names{"xy", "cov", "rgb", "xyz", "sh0", "shN", "rotation", "scaling", "opacity"};
        json backward_calls = json::array();
        std::map<std::string, std::vector<Words>> bw;
        for (int repeat = 1; repeat <= 3; ++repeat) {
            s.upload(s.buffers.at("image_gradient"), adjoint);
            if (read_words(s, s.buffers.at("image_gradient")) != grads["none"][0]) throw std::runtime_error("Adjoint upload not bit-exact");
            op.backward(u, nullptr);
            json call{{"repeat", repeat}, {"adjoint_unchanged", read_words(s, s.buffers.at("image_gradient")) == grads["none"][0]}, {"resident_state_unchanged", read_words(s, s.scene.pixel_state) == state_words}};
            for (const auto& name : names) {
                const auto w = read_words(s, op.gradient(name));
                bw[name].push_back(w);
                call["grad_" + name] = {{"words", w.size()}, {"fnv1a64", fnv1a(w)}, {"bits", w}};
            }
            backward_calls.push_back(call);
        }
        json backward_repeat = json::object();
        for (const auto& name : names) backward_repeat["grad_" + name] = {{"1_vs_2", compare(bw[name][0], bw[name][1])}, {"1_vs_3", compare(bw[name][0], bw[name][2])}, {"2_vs_3", compare(bw[name][1], bw[name][2])}};

        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const json result{{"schema", "apple-masked-boundary-diagnostic-v1"},
                          {"buildIdentity", LFS_MAC_TRAINING_BUILD_ID}, {"device", s.device_name()}, {"budgetBytes", budget}, {"peakOwnedBufferBytes", s.peak_bytes()},
                          {"elapsedSeconds", elapsed}, {"inputsDir", inputs.string()}, {"inputs", in},
                          {"inputsIdentical", {{"rgb32", same_rgb}, {"roi", same_roi}, {"mask", same_mask}}},
                          {"camera", {{"width", width}, {"height", height}, {"fx", ref.fx}, {"fy", ref.fy}, {"cx", ref.cx}, {"cy", ref.cy}, {"world_to_camera", ref.world_to_camera}}},
                          {"gaussians", n}, {"forwardCalls", 1}, {"lossCallCount", loss_calls.size()}, {"backwardCallCount", backward_calls.size()}, {"optimizerCalls", 0},
                          {"residentStateWords", state_words.size()}, {"residentStateFnv1a64", fnv1a(state_words)}, {"residentStateBits", state_words},
                          {"lossCalls", loss_calls}, {"withinRouteRepeats", route_repeat}, {"crossRouteVsNone", cross_route},
                          {"backwardCalls", backward_calls}, {"backwardRepeats", backward_repeat},
                          {"fullTrainingParity", false}, {"cudaCheckpointTransfer", false}, {"productionRouteChange", false}, {"toleranceApplied", false}};
        std::ofstream f(report);
        f << result.dump(1) << '\n';
        if (!f) throw std::runtime_error("Could not write report");
        std::cout << "boundary diagnostic wrote " << report << " in " << elapsed << " s on " << s.device_name() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "boundary diagnostic FAILED: " << e.what() << '\n';
        return 1;
    }
}
