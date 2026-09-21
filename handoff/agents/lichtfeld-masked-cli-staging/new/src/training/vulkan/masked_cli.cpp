/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "masked_cli.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace lfs::training::vulkan::masked_cli {
namespace {
using Json = nlohmann::json;
[[noreturn]] void fail(std::string_view reason) {
    throw std::invalid_argument("Masked CLI: " + std::string(reason));
}
constexpr std::array<std::string_view, 5> options{
    "--mask-mode", "--mask-opacity-power", "--mask-opacity-scale", "--mask-alpha-weight", "--mask-background"};
constexpr std::array<std::string_view, 5> modes{"none", "segment", "ignore", "segment-and-ignore", "alpha-consistent"};
std::string_view name(Mode mode) {
    const auto i = size_t(mode);
    if (i >= modes.size()) fail("unknown mode");
    return modes[i];
}
void valid(const Config& c) {
    (void)name(c.mode);
    if (!std::isfinite(c.opacity_power) || !std::isfinite(c.opacity_scale) || c.opacity_scale < 0 ||
        !std::isfinite(c.alpha_weight) ||
        std::any_of(c.background.begin(), c.background.end(), [](float v) { return !std::isfinite(v); }))
        fail("parameters must be finite; opacity scale must be nonnegative");
}
float number(std::string_view text) {
    float value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || text.size() > 64 || error != std::errc{} || end != text.data() + text.size() || !std::isfinite(value))
        fail("expected finite decimal float without whitespace or suffix");
    return value;
}
void exact(const Json& j, std::initializer_list<const char*> keys) {
    if (!j.is_object() || j.size() != keys.size()) fail("unknown or missing metadata fields");
    for (auto k : keys) if (!j.contains(k)) fail("missing metadata field");
}
void allowed(const Json& j, std::initializer_list<const char*> keys) {
    if (!j.is_object()) fail("expected metadata object");
    for (const auto& [key, value] : j.items()) {
        (void)value;
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) fail("unknown masked metadata field");
    }
}
uint64_t natural(const Json& j) {
    if (!j.is_number_unsigned()) fail("expected unsigned integer metadata");
    return j.get<uint64_t>();
}
std::string string(const Json& j) {
    if (!j.is_string()) fail("expected string metadata");
    return j.get<std::string>();
}
std::string child(const Json& j) {
    const auto s = string(j);
    if (s.empty() || s.size() > 160 || s == "." || s == ".." ||
        s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos)
        fail("payload must be a portable direct child filename");
    return s;
}
std::string file_key(std::string value) {
    // Prepared filenames use ASCII. Also reject aliases on default case-insensitive APFS.
    for (char& c : value) if (c >= 'A' && c <= 'Z') c = char(c + ('a'-'A'));
    return value;
}
struct Spec {
    std::filesystem::path path;
    std::string digest;
    uint64_t bytes;
    size_t pixels;
    DType dtype;
};
struct Specs { size_t width, height; std::optional<Spec> mask, roi; };
Spec plane_spec(const Json& j, const std::filesystem::path& root, size_t h, size_t w,
                bool roi, const Limits& limits, uint64_t& total, std::set<std::string>& files) {
    exact(j, {"file", "bytes", "sha256", "dtype", "layout", "shape"});
    const auto file = child(j.at("file"));
    if (!files.insert(file_key(file)).second) fail("duplicate or aliased payload filename");
    const auto type = string(j.at("dtype"));
    DType dtype;
    if (type == "float32-le") dtype = DType::Float32;
    else if (type == "uint8") dtype = DType::UInt8;
    else if (type == "bool8") dtype = DType::Bool;
    else fail("unsupported plane dtype");
    if (roi && dtype != DType::Float32) fail("ROI requires float32-le");
    if (j.at("layout") != "HW" || !j.at("shape").is_array() || j.at("shape").size() != 2 ||
        natural(j.at("shape")[0]) != h || natural(j.at("shape")[1]) != w)
        fail("plane requires exact contiguous HW camera shape");
    const uint64_t bytes = uint64_t(h) * w * (dtype == DType::Float32 ? 4 : 1);
    if (natural(j.at("bytes")) != bytes) fail("plane byte extent mismatch");
    if (bytes > limits.max_plane_bytes || bytes > limits.max_total_bytes - total)
        fail("prepared mask byte budget exceeded");
    total += bytes;
    auto hash = string(j.at("sha256"));
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        fail("expected lowercase SHA256");
    return {root / file, std::move(hash), bytes, h*w, dtype};
}
Plane read_plane(const Spec& s, const Read& read, const Hash& hash) {
    // Do not canonicalize a payload symlink into an accepted target. The reader
    // additionally checks all ancestors, hard links and pre/post identity.
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(s.path)))
        fail("payload must be an existing regular file, never a symlink");
    if (std::filesystem::hard_link_count(s.path) != 1) fail("hard-linked payload is unsupported");
    const auto bytes = read(s.path, s.bytes);
    if (bytes.size() != s.bytes) fail("truncated or oversized plane payload");
    if (hash(bytes) != s.digest) fail("plane checksum mismatch");
    if (s.dtype == DType::Float32) {
        for (size_t i = 0; i < s.pixels; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, bytes.data() + i*4, 4);
            if ((bits & 0x7f800000u) == 0x7f800000u) fail("nonfinite prepared Float32 pixel");
        }
    } else if (s.dtype == DType::Bool &&
               std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0} && b != std::byte{1}; }))
        fail("bool8 requires literal 0 or 1 bytes");
    Plane out{s.dtype, std::vector<float>((bytes.size()+3)/4, 0.f)};
    std::memcpy(out.words.data(), bytes.data(), bytes.size()); // no pixel arithmetic
    return out;
}
} // namespace
bool is_option(std::string_view key) { return std::find(options.begin(), options.end(), key) != options.end(); }
std::optional<Config> parse(const Arguments& args) {
    for (const auto& [key, value] : args) {
        (void)value;
        if (key.starts_with("--mask-") && !is_option(key)) fail("unknown mask option");
        if (is_option(key) && !args.contains("--mask-mode")) fail("mask options require explicit --mask-mode");
    }
    if (!args.contains("--mask-mode")) return std::nullopt;
    Config c;
    const auto it = std::find(modes.begin(), modes.end(), args.at("--mask-mode"));
    if (it == modes.end()) fail("unsupported mask mode");
    c.mode = Mode(it - modes.begin());
    const bool opacity = c.mode == Mode::Segment || c.mode == Mode::SegmentAndIgnore;
    for (const char* k : {"--mask-opacity-power", "--mask-opacity-scale"})
        if (args.contains(k) && !opacity) fail("opacity options require segment or segment-and-ignore");
    if (args.contains("--mask-alpha-weight") && c.mode != Mode::AlphaConsistent)
        fail("alpha weight requires alpha-consistent");
    if (args.contains("--mask-opacity-power")) c.opacity_power = number(args.at("--mask-opacity-power"));
    if (args.contains("--mask-opacity-scale")) c.opacity_scale = number(args.at("--mask-opacity-scale"));
    if (args.contains("--mask-alpha-weight")) c.alpha_weight = number(args.at("--mask-alpha-weight"));
    if (args.contains("--mask-background")) {
        std::string_view v = args.at("--mask-background");
        for (size_t i = 0; i < 3; ++i) {
            const auto comma = v.find(',');
            if ((i < 2) != (comma != std::string_view::npos)) fail("background requires exactly r,g,b");
            c.background[i] = number(v.substr(0, comma));
            if (i < 2) v.remove_prefix(comma+1);
        }
    }
    valid(c);
    return c;
}
void admit(const std::optional<Config>& c, std::string_view loss, float ssim,
           std::string_view strategy, float depth, float scale, float opacity, bool resume, bool inspection) {
    if (!c) return; // Legacy parser/recipes remain authoritative and unchanged.
    valid(*c);
    if (resume || inspection) fail("masked resume/inspection unsupported until prepared proof inventory and recipe admission are extended");
    if (loss != "l1" && loss != "l1-ssim") fail("masked route supports coupled L1/SSIM only");
    if (!std::isfinite(ssim) || ssim < 0 || ssim > 1 || (loss == "l1" && ssim != 0)) fail("invalid masked SSIM weight");
    if (strategy != "fixed-count" || depth != 0 || scale != 0 || opacity != 0)
        fail("first masked slice requires fixed-count and zero depth/scale/opacity regularization weights");
}
Json recipe(const Json& original, const std::optional<Config>& c) {
    if (!c) return original;
    valid(*c);
    if (!original.is_object() || original.at("version") != 2 || original.contains("masked_loss")) fail("expected original recipe v2");
    Json out = original;
    out["version"] = 3;
    out["masked_loss"] = {{"schema", "apple-masked-recipe-v1"}, {"mode", name(c->mode)},
        {"opacity_power", c->opacity_power}, {"opacity_scale", c->opacity_scale}, {"alpha_weight", c->alpha_weight},
        {"background", c->background}, {"background_layout", "color"}, {"route", "coupled"},
        {"target_layout", "HWC"}, {"target_dtype", "per-frame-rgb8-else-rgb32"},
        {"preparation", "evaluate-ready-no-transform"}, {"roi", "per-frame-explicit"},
        {"continuation_supported", false}};
    return out;
}
std::vector<Frame> load(const Json& manifest, const std::filesystem::path& path,
                        const std::optional<Config>& c, const Read& read, const Hash& hash, Limits limits) {
    const bool declared = manifest.contains("masked_loss");
    const auto& frames = manifest.at("frames");
    if (!frames.is_array() || frames.empty()) fail("invalid prepared frame array");
    if (!c) {
        if (declared || manifest.at("schema_version") != 1 || manifest.at("kind") != "lichtfeld-apple-experimental-rgb")
            fail("masked dataset requires explicit --mask-mode");
        for (const auto& f : frames)
            if (f.contains("prepared_mask") || f.contains("roi")) fail("mask/ROI fields require explicit --mask-mode");
        return {};
    }
    valid(*c);
    if (std::endian::native != std::endian::little || sizeof(float) != 4 || !std::numeric_limits<float>::is_iec559)
        fail("prepared tensors require IEEE binary32 little-endian host");
    if (path.empty() || !path.is_absolute() || path != path.lexically_normal() ||
        path.string().find('\0') != std::string::npos || std::filesystem::canonical(path) != path)
        fail("manifest path must be canonical absolute");
    if (!read || !hash) fail("trusted IO callbacks required");
    if (!limits.max_frames || limits.max_frames > 256 || !limits.max_plane_bytes || limits.max_plane_bytes > 64ull*1024*1024 ||
        !limits.max_total_bytes || limits.max_total_bytes > 256ull*1024*1024 || frames.size() > limits.max_frames)
        fail("invalid limits or excessive frame count");
    if (natural(manifest.at("schema_version")) != 2 || manifest.at("kind") != "lichtfeld-apple-experimental-masked-rgb" ||
        manifest.at("rgb_encoding") != "uint8-div-255-no-gamma-transform" || !declared)
        fail("expected explicit masked dataset v2");
    exact(manifest.at("masked_loss"), {"schema", "preparation", "rgb_layout"});
    if (manifest.at("masked_loss") != Json{{"schema", "apple-prepared-masks-v1"},
        {"preparation", "evaluate-ready-no-transform"}, {"rgb_layout", "HWC"}})
        fail("unsupported mask preparation or RGB layout");
    if (manifest.contains("depth")) fail("masked depth dataset is unsupported in this slice");
    allowed(manifest, {"schema_version", "kind", "rgb_encoding", "source", "evaluationSplitProof", "frames", "masked_loss"});
    std::vector<Specs> specs;
    std::set<std::string> files{file_key(path.filename().string())}, names;
    // Reserve original file names first: no mask/ROI alias of any frame's RGB.
    for (const auto& f : frames) {
        const auto n = string(f.at("name"));
        if (n.empty() || n.size() > 4096 || !names.insert(n).second) fail("invalid or duplicate frame name");
        if (f.contains("depth") || f.contains("depth_sha256") || f.contains("depth_valid_pixels"))
            fail("masked depth frame is unsupported in this slice");
        allowed(f, {"name", "split", "camera", "rgb", "sha256", "rgb8", "rgb8_sha256", "prepared_mask", "roi"});
        if (!f.contains("rgb") || !f.contains("sha256") || (f.contains("rgb8") != f.contains("rgb8_sha256")))
            fail("incomplete RGB payload declaration");
        for (const char* key : {"rgb", "rgb8"}) if (f.contains(key))
            if (!files.insert(file_key(child(f.at(key)))).second) fail("duplicate or aliased payload filename");
    }
    uint64_t total = 0;
    bool train = false;
    for (const auto& f : frames) {
        const auto split = string(f.at("split"));
        if (split != "train" && split != "holdout") fail("invalid frame split");
        train |= split == "train";
        const auto& cam = f.at("camera");
        exact(cam, {"width", "height", "fx", "fy", "cx", "cy", "world_to_camera"});
        const auto w = natural(cam.at("width")), h = natural(cam.at("height"));
        if (!w || !h || w > 4096 || h > 4096) fail("camera dimensions outside 1..4096");
        Specs s{size_t(w), size_t(h), {}, {}};
        const bool has_mask = f.contains("prepared_mask"), has_roi = f.contains("roi");
        if ((c->mode == Mode::None && has_mask) || (c->mode != Mode::None && !has_mask))
            fail("mask presence must match explicit mode");
        if ((c->mode == Mode::None || c->mode == Mode::AlphaConsistent) && !has_roi)
            fail("None/AlphaConsistent require real ROI; unmasked branch is distinct");
        if (has_mask) s.mask = plane_spec(f.at("prepared_mask"), path.parent_path(), h, w, false, limits, total, files);
        if (has_roi) s.roi = plane_spec(f.at("roi"), path.parent_path(), h, w, true, limits, total, files);
        specs.push_back(std::move(s));
    }
    if (!train) fail("dataset contains no training frames");
    std::vector<Frame> out;
    for (const auto& s : specs) {
        Frame f{s.width, s.height, {}, {}};
        if (s.mask) f.mask = read_plane(*s.mask, read, hash);
        if (s.roi) f.roi = read_plane(*s.roi, read, hash);
        out.push_back(std::move(f));
    }
    return out; // Caller receives complete data only; exception publishes nothing.
}
} // namespace lfs::training::vulkan::masked_cli
