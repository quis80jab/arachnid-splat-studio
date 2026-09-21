/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
// CPU admission/loading only. No renderer, tensor math or Vulkan dependency.
#include <nlohmann/json.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lfs::training::vulkan::masked_cli {
enum class Mode { None, Segment, Ignore, SegmentAndIgnore, AlphaConsistent };
enum class DType { Float32, UInt8, Bool };
struct Config {
    Mode mode = Mode::None;
    float opacity_power = 2, opacity_scale = 1, alpha_weight = 10;
    std::array<float, 3> background{0, 0, 0};
};
using Arguments = std::map<std::string, std::string>;
// Parser recognizes only new flags. Existing CLI retains its original parser.
bool is_option(std::string_view key);
std::optional<Config> parse(const Arguments& args);
// Explicit first-slice boundaries; no silent option suppression or RNG reset.
void admit(const std::optional<Config>& config, std::string_view loss, float ssim_weight,
           std::string_view strategy, float depth_weight, float scale_reg,
           float opacity_reg, bool resume, bool inspection);
nlohmann::json recipe(const nlohmann::json& original, const std::optional<Config>& config);
struct Limits {
    size_t max_frames = 256;
    uint64_t max_plane_bytes = 64ull * 1024 * 1024;
    uint64_t max_total_bytes = 256ull * 1024 * 1024;
};
struct Plane {
    DType dtype;
    std::vector<float> words; // Float32 bits or packed byte/bool words, zero tail.
};
struct Frame {
    size_t width, height;
    std::optional<Plane> mask, roi;
};
// Callbacks MUST be supplied by native trusted code, not paths/proofs from HTTP.
// Reader: all-component no-symlink regular-file, no hard links, stable descriptor
// and path identities throughout bounded read. Native supplies read_stable_input.
// Digest: SHA256 of these exact returned bytes. Native supplies input_sha256.
using Read = std::function<std::vector<std::byte>(const std::filesystem::path&, uint64_t)>;
using Hash = std::function<std::string(std::span<const std::byte>)>;
// Metadata for every frame is checked before the first payload read. No writes.
// New mask/ROI payloads validated/packed once, before Session/output creation.
// Disabled path returns empty and refuses mask declarations instead of ignoring.
// Manifest path is canonical absolute, already read by native stable input IO.
std::vector<Frame> load(const nlohmann::json& manifest, const std::filesystem::path& manifest_path,
                        const std::optional<Config>& config, const Read&, const Hash&,
                        Limits limits = {});
} // namespace lfs::training::vulkan::masked_cli
