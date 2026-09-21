/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "build_identity.hpp"
#include "checkpoint.hpp"
#include "depth.hpp"
#include "operations.hpp"
#include "masked_cli.hpp"
#include "refinement.hpp"
#include "regularization.hpp"
#include "resume_inspection.hpp"
#include "runtime_files.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <sstream>

using namespace lfs::training::vulkan;
using json = nlohmann::json;
namespace {
    volatile std::sig_atomic_t cancelled = 0;
    void cancel(int) { cancelled = 1; }
    std::string sha256(std::span<const std::byte> bytes) {
        if (bytes.size() > std::numeric_limits<CC_LONG>::max())
            throw std::runtime_error("Input too large to checksum");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        for (auto c : digest) {
            result += hex[c >> 4];
            result += hex[c & 15];
        }
        return result;
    }
    std::string text(const std::filesystem::path& path, size_t limit = 16 * 1024 * 1024) {
        const auto n = std::filesystem::file_size(path);
        if (n > limit)
            throw std::runtime_error("Metadata exceeds read limit");
        std::ifstream in(path, std::ios::binary);
        std::string result(n, '\0');
        if (!in.read(result.data(), n))
            throw std::runtime_error("Cannot read " + path.string());
        return result;
    }
    void write_json(const std::filesystem::path& path, const json& value) {
        const auto part = path.string() + ".part";
        std::ofstream out(part);
        out << value.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Cannot write report");
        std::filesystem::rename(part, path);
    }
    json capabilities() { return {
        {"schemaVersion", 1},
        {"backend", "apple-vulkan-experimental"},
        {"label", "This Mac · Apple GPU (experimental)"},
        {"pinnedRevision", kCheckpointPinnedRef},
        {"buildIdentity", LFS_MAC_TRAINING_BUILD_ID},
        {"fullTrainingParity", false},
        {"cudaRuntimeRequired", false},
        {"productionTraining", false},
        {"experimentalTraining", true},
        {"bufferBudgetBytes", Session::default_budget},
        {"precision", "fp32; Metal fast math disabled"},
        {"rasterizers", {"vulkan-pinhole"}},
        {"strategies", {"fixed-count", "gradient-refine"}},
        {"losses", {"l1", "l2", "l1-ssim"}},
        {"metricDepthLoss", "expected-camera-z-l1-experimental"},
        {"regularization", {"scale-activated-mean", "opacity-activated-mean"}},
        {"checkpointFormat", "apple-fp32-v1"},
        {"refinementCheckpointFormat", "apple-fp32-v2"},
        {"checkpointInspection", "apple-resume-inspection-v1"},
        {"runtimeFileInventory", "apple-runtime-files-v1"},
        {"maxRefinementGaussians", 2000000},
        {"cudaCheckpointTransfer", false},
        {"unsupported", {"fastgs-parity", "gsplat-3dgut-parity", "edge-parity", "mrnf", "mcmc", "igs+", "masks", "depth-loss-cuda-parity", "normal-loss", "bilateral-grid", "ppisp", "sparsity", "multi-depth-wave", "CUDA-resume"}}}; }
    struct Frame {
        std::string name, key, split, uint8_key, depth_key, mask_key, roi_key;
        std::optional<masked_cli::DType> mask_dtype;
        size_t depth_valid_pixels = 0;
        unsigned width, height;
        lfs::mac_preview::Camera camera;
    };
    mask::Mode native_mask_mode(masked_cli::Mode m) {
        switch (m) {
        case masked_cli::Mode::None: return mask::Mode::None;
        case masked_cli::Mode::Segment: return mask::Mode::Segment;
        case masked_cli::Mode::Ignore: return mask::Mode::Ignore;
        case masked_cli::Mode::SegmentAndIgnore: return mask::Mode::SegmentAndIgnore;
        case masked_cli::Mode::AlphaConsistent: return mask::Mode::AlphaConsistent;
        }
        throw std::invalid_argument("Unknown masked CLI mode");
    }
    mask::DType native_mask_dtype(masked_cli::DType d) {
        switch (d) {
        case masked_cli::DType::Float32: return mask::DType::Float32;
        case masked_cli::DType::UInt8: return mask::DType::UInt8;
        case masked_cli::DType::Bool: return mask::DType::Bool;
        }
        throw std::invalid_argument("Unknown masked CLI dtype");
    }
    bool write_ply(const std::filesystem::path& path, const lfs::mac_preview::Scene& scene) {
        if (std::endian::native != std::endian::little)
            throw std::runtime_error("PLY writer requires little endian host");
        const auto part = path.string() + ".part";
        std::ofstream out(part, std::ios::binary);
        const unsigned rest = ((scene.sh_degree + 1) * (scene.sh_degree + 1) - 1) * 3;
        out << "ply\nformat binary_little_endian 1.0\ncomment Experimental Apple GPU training; not CUDA parity qualified\nelement vertex " << scene.size() << '\n';
        for (auto name : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"})
            out << "property float " << name << '\n';
        for (unsigned j = 0; j < rest; ++j)
            out << "property float f_rest_" << j << '\n';
        for (auto name : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
            out << "property float " << name << '\n';
        out << "end_header\n";
        auto put = [&](float value) {if(!std::isfinite(value))throw std::runtime_error("Cannot export nonfinite Gaussian");out.write(reinterpret_cast<const char*>(&value),4); };
        for (size_t i = 0; i < scene.size(); ++i) {
            if (i && i % 8192 == 0)
                std::cout << json{{"stage", "export"}, {"written", i}, {"total", scene.size()}}.dump() << std::endl;
            if (cancelled) {
                out.close();
                std::filesystem::remove(part);
                return false;
            }
            for (unsigned c = 0; c < 3; ++c)
                put(scene.xyz[i * 3 + c]);
            for (unsigned c = 0; c < 3; ++c)
                put(0);
            for (unsigned c = 0; c < 3; ++c)
                put(scene.sh0[i * 3 + c]);
            for (unsigned c = 0; c < 3; ++c)
                for (unsigned k = 0; k < rest / 3; ++k)
                    put(scene.sh_rest[lfs::mac_preview::sh_offset(i, k, c, scene.sh_slots)]);
            put(scene.opacity_logits[i]);
            for (unsigned c = 0; c < 3; ++c)
                put(scene.log_scales[3 * i + c]);
            for (unsigned c = 0; c < 4; ++c)
                put(scene.rotations[4 * i + c]);
        }
        out.close();
        if (!out)
            throw std::runtime_error("PLY export failed");
        auto verified = lfs::mac_preview::read_ply(part);
        if (verified.size() != scene.size() || verified.xyz != scene.xyz || verified.sh0 != scene.sh0)
            throw std::runtime_error("Exported PLY failed reopen verification");
        if (cancelled) {
            std::filesystem::remove(part);
            return false;
        }
        std::filesystem::rename(part, path);
        return true;
    }
} // namespace
int main(int argc, char** argv) {
    std::filesystem::path output;
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "--runtime-files-json") {
            if (argc != 2)
                throw std::runtime_error("--runtime-files-json takes no arguments and cannot launch training");
            std::cout << runtime_files(LFS_MAC_TRAINING_BUILD_ID).dump() << '\n';
            return 0;
        }
        std::map<std::string, std::string> args;
        bool experimental = false;
        std::unique_ptr<ResumeInspection> inspection;
        if (argc == 3 && std::string_view(argv[1]) == "--inspect-resume-json") {
            inspection = std::make_unique<ResumeInspection>(argv[2], LFS_MAC_TRAINING_BUILD_ID);
            args = inspection->arguments();
            experimental = true; // inspection only, never permits a training step
        }
        for (int i = inspection ? argc : 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--capabilities") {
                std::cout << capabilities().dump() << '\n';
                return 0;
            }
            if (key == "--experimental") {
                experimental = true;
                continue;
            }
            if (key == "--help") {
                std::cout << "Experimental Apple GPU trainer\n--experimental --dataset dataset.json (--seed-ply model.ply | --resume checkpoint.lfapple) --output NEW_DIR --iterations TOTAL [--loss l1|l2|l1-ssim] [--ssim-weight 0.2] [--depth-weight 0.1] [--scale-reg 0] [--opacity-reg 0] [--budget-mib 24576] [--seed 1] [--lr-scale 1]\nOptional --strategy gradient-refine --max-gaussians 1000000 --refine-every 100 --grow-fraction 0.02 --gradient-threshold 0.0002 --prune-opacity 0.0039215686\nThis experimental gradient policy is not MRNF/MCMC/IGS parity.\nStaged masked dataset v2: --mask-mode none|segment|ignore|segment-and-ignore|alpha-consistent [--mask-opacity-power 2] [--mask-opacity-scale 1] [--mask-alpha-weight 10] [--mask-background r,g,b]. Fixed-count L1/coupled SSIM only; no masked resume or depth/regularizer combination yet.\n";
                return 0;
            }
            if (key != "--dataset" && key != "--seed-ply" && key != "--resume" && key != "--output" && key != "--iterations" && key != "--loss" && key != "--budget-mib" && key != "--seed" && key != "--lr-scale" && key != "--ssim-weight" && key != "--strategy" && key != "--max-gaussians" && key != "--refine-every" && key != "--grow-fraction" && key != "--gradient-threshold" && key != "--prune-opacity" && key != "--depth-weight" && key != "--scale-reg" && key != "--opacity-reg" && !masked_cli::is_option(key))
                throw std::runtime_error("Unsupported training option: " + key);
            if (i + 1 >= argc || !args.emplace(key, argv[++i]).second)
                throw std::runtime_error("Missing or duplicate argument: " + key);
        }
        if (!experimental)
            throw std::runtime_error("This backend is not parity qualified. Explicit --experimental is required; no remote fallback.");
        for (auto required : {"--dataset", "--output", "--iterations"})
            if (!args.contains(required) && !(inspection && std::string_view(required) == "--output"))
                throw std::runtime_error(std::string("Missing ") + required);
        if (args.contains("--seed-ply") == args.contains("--resume"))
            throw std::runtime_error("Choose exactly one of --seed-ply and --resume");
        if (args.contains("--resume") && args.contains("--seed"))
            throw std::runtime_error("Resume restores the saved RNG; --seed cannot override it");
        const auto parse_uint = [](const std::string& value) {size_t end=0;auto n=std::stoull(value,&end);if(end!=value.size()||value.starts_with('-'))throw std::runtime_error("Expected unsigned integer");return n; };
        const auto regularizer_weight = [&](const char* key) {
            if (!args.contains(key))
                return 0.f;
            size_t end = 0;
            const float value = std::stof(args.at(key), &end);
            if (end != args.at(key).size() || !std::isfinite(value) || value < 0)
                throw std::runtime_error(std::string(key) + " must be finite and nonnegative");
            return value;
        };
        const float scale_reg = regularizer_weight("--scale-reg"), opacity_reg = regularizer_weight("--opacity-reg");
        const uint64_t iterations = parse_uint(args.at("--iterations"));
        if (!iterations || iterations > 1'000'000)
            throw std::runtime_error("Iterations must be 1..1000000");
        const auto strategy = args.contains("--strategy") ? args.at("--strategy") : "fixed-count";
        if (strategy != "fixed-count" && strategy != "gradient-refine")
            throw std::runtime_error("Unsupported strategy; only fixed-count and explicit experimental gradient-refine are implemented");
        RefinementConfig refine_config;
        uint64_t refine_every = 100;
        if (strategy == "fixed-count") {
            for (const auto* key : {"--max-gaussians", "--refine-every", "--grow-fraction", "--gradient-threshold", "--prune-opacity"})
                if (args.contains(key))
                    throw std::runtime_error(std::string(key) + " requires gradient-refine; refusing ignored options");
        } else {
            auto cap = args.contains("--max-gaussians") ? parse_uint(args.at("--max-gaussians")) : 1'000'000;
            refine_every = args.contains("--refine-every") ? parse_uint(args.at("--refine-every")) : 100;
            if (!cap || cap > 2'000'000 || !refine_every || refine_every > 1'000'000)
                throw std::runtime_error("Invalid refinement cap or interval");
            refine_config.max_gaussians = cap;
            const auto number = [&](const char* key, float fallback) {if(!args.contains(key))return fallback;size_t end=0;float v=std::stof(args.at(key),&end);if(end!=args.at(key).size()||!std::isfinite(v))throw std::runtime_error("Invalid refinement number");return v; };
            refine_config.grow_fraction = number("--grow-fraction", .02f);
            refine_config.gradient_threshold = number("--gradient-threshold", .0002f);
            refine_config.prune_opacity = number("--prune-opacity", 1.f / 255.f);
            if (refine_config.grow_fraction < 0 || refine_config.grow_fraction > 1 || refine_config.gradient_threshold < 0 || refine_config.prune_opacity < 0 || refine_config.prune_opacity >= 1)
                throw std::runtime_error("Refinement fractions/thresholds are out of range");
        }
        const json refinement_config = strategy == "fixed-count" ? json(nullptr) : json{{"maxGaussians", refine_config.max_gaussians}, {"refineEvery", refine_every}, {"growFraction", refine_config.grow_fraction}, {"gradientThreshold", refine_config.gradient_threshold}, {"pruneOpacity", refine_config.prune_opacity}, {"selection", "max-normalized-screen-gradient-topk-stable-ties"}, {"split", "pinned-long-axis"}};
        auto budget_mib = args.contains("--budget-mib") ? parse_uint(args.at("--budget-mib")) : 24576;
        if (budget_mib < 64 || budget_mib > 24576)
            throw std::runtime_error("Budget must be 64..24576 MiB");
        const auto loss_name = args.contains("--loss") ? args.at("--loss") : "l1";
        if (loss_name != "l1" && loss_name != "l2" && loss_name != "l1-ssim")
            throw std::runtime_error("Supported losses: l1, l2, l1-ssim");
        float ssim_weight = loss_name == "l1-ssim" ? 0.2f : 0.0f;
        if (args.contains("--ssim-weight")) {
            if (loss_name != "l1-ssim")
                throw std::runtime_error("SSIM weight requires --loss l1-ssim");
            size_t end = 0;
            ssim_weight = std::stof(args.at("--ssim-weight"), &end);
            if (end != args.at("--ssim-weight").size() || !std::isfinite(ssim_weight) || ssim_weight < 0 || ssim_weight > 1)
                throw std::runtime_error("SSIM weight must be finite in [0,1]");
        }
        float depth_weight = 0;
        if (args.contains("--depth-weight")) {
            size_t end;
            depth_weight = std::stof(args.at("--depth-weight"), &end);
            if (end != args.at("--depth-weight").size() || !std::isfinite(depth_weight) || depth_weight < 0 || depth_weight > 10)
                throw std::runtime_error("Depth weight must be finite in [0,10]");
        }
        const auto mask_config = masked_cli::parse(args);
        masked_cli::admit(mask_config, loss_name, ssim_weight, strategy, depth_weight,
                          scale_reg, opacity_reg, args.contains("--resume"), bool(inspection));
        const std::array<float, 3> background = mask_config ? mask_config->background : std::array<float, 3>{0, 0, 0};
        double lr_scale = 1;
        if (args.contains("--lr-scale")) {
            size_t end;
            lr_scale = std::stod(args.at("--lr-scale"), &end);
            if (end != args.at("--lr-scale").size())
                throw std::runtime_error("Invalid LR scale");
        }
        if (!std::isfinite(lr_scale) || lr_scale <= 0 || lr_scale > 100)
            throw std::runtime_error("LR scale must be finite in (0,100]");
        if (!inspection) {
            output = std::filesystem::absolute(args.at("--output"));
            if (std::filesystem::exists(output))
                throw std::runtime_error("Output must be a new directory to preserve prior good artifacts");
        }
        const auto read_input = [&](const std::filesystem::path& path, uint64_t limit) {
            json proof;
            auto data = read_stable_input(path, limit, &proof);
            if (inspection) inspection->record_prepared(proof);
            return data;
        };
        const auto manifest_path = std::filesystem::canonical(args.at("--dataset"));
        const auto manifest_bytes = read_input(manifest_path, 16 * 1024 * 1024);
        const std::string manifest_text(reinterpret_cast<const char*>(manifest_bytes.data()), manifest_bytes.size());
        const auto manifest = strict_input_json(manifest_text);
        // Exact new manifest/plane contract is CPU-admitted before Session.
        // Callback uses the existing descriptor/path-stable no-links reader.
        // Masked inspection/resume is refused above: the v1 proof inventory
        // deliberately cannot authorize these new inputs yet.
        auto masked_frames = masked_cli::load(manifest, manifest_path, mask_config, read_input, input_sha256);
        const auto dataset_id = sha256(std::as_bytes(std::span{manifest_text.data(), manifest_text.size()}));
        if (!manifest.at("frames").is_array() || manifest.at("frames").empty() ||
            (inspection && manifest.at("frames").size() > 256))
            throw std::runtime_error("Invalid or excessive prepared frame count");
        std::unique_ptr<Session> session;
        if (!inspection) session = std::make_unique<Session>(lfs::mac_preview::find_shaders({}), budget_mib * 1024 * 1024);
        const bool has_depth = depth_weight > 0 || manifest.contains("depth");
        // Recorded metric targets also support a zero-weight control: evaluate
        // geometry identically while leaving its training gradient disabled.
        if (has_depth) {
            const auto meta = manifest.value("depth", json::object());
            if (meta.value("units", "") != "m" || meta.value("representation", "") != "camera-z" ||
                meta.value("registeredTo", "") != "color" || !meta.value("registrationVerified", false))
                throw std::runtime_error("Depth loss requires verified registered camera-z metres; relative predictions cannot be used as metric depth");
        }
        std::vector<Frame> frames;
        std::vector<size_t> training, holdout;
        std::set<std::string> frame_names;
        for (const auto& record : manifest.at("frames")) {
            Frame f;
            f.name = record.at("name");
            if (f.name.empty() || !frame_names.insert(f.name).second)
                throw std::runtime_error("Missing or duplicate prepared camera name");
            f.split = record.at("split");
            f.key = "input_" + std::to_string(frames.size());
            const auto& camera = record.at("camera");
            if (!camera.at("width").is_number_unsigned() || !camera.at("height").is_number_unsigned() ||
                camera.at("width").get<uint64_t>() > 4096 || camera.at("height").get<uint64_t>() > 4096)
                throw std::runtime_error("Frame dimensions must be bounded integers");
            f.width = camera.at("width");
            f.height = camera.at("height");
            if (!f.width || !f.height || f.width > 4096 || f.height > 4096)
                throw std::runtime_error("Unsupported frame dimensions");
            lfs::mac_preview::Camera::Reference ref;
            ref.width = f.width;
            ref.height = f.height;
            ref.fx = camera.at("fx");
            ref.fy = camera.at("fy");
            ref.cx = camera.at("cx");
            ref.cy = camera.at("cy");
            ref.world_to_camera = camera.at("world_to_camera").get<std::array<float, 16>>();
            f.camera.set_reference(ref);
            const auto relative = std::filesystem::path(record.at("rgb").get<std::string>());
            if (relative.is_absolute() || relative.has_parent_path())
                throw std::runtime_error("Dataset RGB must be a direct child filename");
            const auto rgb_path = std::filesystem::canonical(manifest_path.parent_path() / relative);
            if (rgb_path.parent_path() != manifest_path.parent_path())
                throw std::runtime_error("RGB symlink escapes dataset");
            const size_t elements = size_t(f.width) * f.height * 3;
            if (std::filesystem::file_size(rgb_path) != elements * 4)
                throw std::runtime_error("RGB tensor byte length mismatch");
            const auto rgb_bytes = read_input(rgb_path, elements * 4);
            if (rgb_bytes.size() != elements * 4)
                throw std::runtime_error("Truncated RGB tensor");
            std::vector<float> rgb(elements);
            std::memcpy(rgb.data(), rgb_bytes.data(), rgb_bytes.size());
            if (sha256(std::as_bytes(std::span{rgb})) != record.at("sha256").get<std::string>())
                throw std::runtime_error("RGB tensor checksum mismatch");
            for (float value : rgb)
                if (!std::isfinite(value) || value < 0 || value > 1)
                    throw std::runtime_error("RGB tensor outside finite [0,1]");
            if (session) session->upload(session->buffers[f.key], rgb);
            if (record.contains("rgb8")) {
                const auto rel8 = std::filesystem::path(record.at("rgb8").get<std::string>());
                if (rel8.is_absolute() || rel8.has_parent_path())
                    throw std::runtime_error("Dataset uint8 RGB must be a direct child filename");
                const auto path8 = std::filesystem::canonical(manifest_path.parent_path() / rel8);
                if (path8.parent_path() != manifest_path.parent_path() || std::filesystem::file_size(path8) != elements)
                    throw std::runtime_error("Uint8 RGB path or tensor length mismatch");
                const auto payload8 = read_input(path8, elements);
                if (payload8.size() != elements || sha256(payload8) != record.at("rgb8_sha256").get<std::string>())
                    throw std::runtime_error("Uint8 RGB tensor checksum mismatch");
                std::vector<uint8_t> bytes8(elements);
                std::memcpy(bytes8.data(), payload8.data(), elements);
                for (size_t i = 0; i < elements; ++i)
                    if (rgb[i] != static_cast<float>(double(bytes8[i]) / 255.0))
                        throw std::runtime_error("Uint8 and normalized RGB tensors disagree");
                f.uint8_key = f.key + "_uint8";
                if (session) session->upload(session->buffers[f.uint8_key], pack_loss_target_uint8(bytes8));
            }
            if (has_depth) {
                const auto relative_depth = std::filesystem::path(record.at("depth").get<std::string>());
                if (relative_depth.is_absolute() || relative_depth.has_parent_path())
                    throw std::runtime_error("Dataset depth must be a direct child filename");
                const auto depth_path = std::filesystem::canonical(manifest_path.parent_path() / relative_depth);
                const size_t pixels = size_t(f.width) * f.height;
                if (depth_path.parent_path() != manifest_path.parent_path() || std::filesystem::file_size(depth_path) != pixels * 4)
                    throw std::runtime_error("Depth tensor path or dimensions mismatch");
                const auto depth_bytes = read_input(depth_path, pixels * 4);
                if (depth_bytes.size() != pixels * 4 || sha256(depth_bytes) != record.at("depth_sha256").get<std::string>())
                    throw std::runtime_error("Depth tensor checksum mismatch");
                std::vector<float> metres(pixels);
                std::memcpy(metres.data(), depth_bytes.data(), depth_bytes.size());
                for (float z : metres) {
                    if (!std::isfinite(z) || z < 0)
                        throw std::runtime_error("Metric depth must be finite and nonnegative; zero is invalid");
                    f.depth_valid_pixels += z > 0;
                }
                if (!f.depth_valid_pixels || f.depth_valid_pixels != record.at("depth_valid_pixels").get<size_t>())
                    throw std::runtime_error("Metric depth validity count mismatch or empty frame");
                f.depth_key = f.key + "_depth";
                if (session) session->upload(session->buffers[f.depth_key], metres);
            }
            if (mask_config) {
                auto& prepared = masked_frames.at(frames.size());
                if (prepared.width != f.width || prepared.height != f.height)
                    throw std::runtime_error("Masked frame dimensions changed after preflight");
                if (prepared.mask) {
                    f.mask_key = f.key + "_prepared_mask";
                    f.mask_dtype = prepared.mask->dtype;
                    if (session) session->upload(session->buffers[f.mask_key], prepared.mask->words);
                }
                if (prepared.roi) {
                    f.roi_key = f.key + "_roi";
                    if (session) session->upload(session->buffers[f.roi_key], prepared.roi->words);
                }
                // Only uploaded immutable bytes are used after admission.
                prepared.mask.reset(); prepared.roi.reset();
            }
            if (f.split == "train")
                training.push_back(frames.size());
            else if (f.split == "holdout")
                holdout.push_back(frames.size());
            else
                throw std::runtime_error("Invalid dataset split");
            frames.push_back(std::move(f));
        }
        if (training.empty())
            throw std::runtime_error("Dataset contains no training frames");
        std::array<double, 6> rates{0.000016, 0.0025, 0.0025 / 20, 0.005, 0.001, 0.025};
        for (auto& rate : rates)
            rate *= lr_scale;
        const json regularization_config = {{"scaleWeight", scale_reg}, {"opacityWeight", opacity_reg}, {"parameterization", "activated-mean-raw-gradient"}};
        const json recipe = masked_cli::recipe(json{{"version", 2}, {"backend", "apple-vulkan-experimental"}, {"build_identity", LFS_MAC_TRAINING_BUILD_ID}, {"sampling", "mt19937_64-modulo-training-count"}, {"rates", rates}, {"adam_beta1", 0.9}, {"adam_beta2", 0.999}, {"adam_epsilon", 1e-15}, {"loss", loss_name}, {"ssim_weight", ssim_weight}, {"depth_weight", depth_weight}, {"regularization", regularization_config}, {"rasterizer", "vulkan-pinhole"}, {"optimizer", "dense-fp32"}, {"precision", "fp32-precise"}, {"strategy", strategy}, {"refinement", refinement_config}}, mask_config);
        const uint64_t seed = args.contains("--seed") ? parse_uint(args.at("--seed")) : 1;
        std::mt19937_64 random(seed);
        uint64_t iteration = 0;
        uint64_t initial_gaussians = 0, refine_windows = 0, total_split = 0, total_pruned = 0, topology_changes = 0;
        json topology_events = json::array();
        std::optional<Checkpoint> resumed;
        if (args.contains("--resume")) {
            resumed = inspection ? inspection->checkpoint() : load_checkpoint(args.at("--resume"));
            auto& state = *resumed;
            validate_training_scene(state.scene);
            if (state.schedule_state.value("recipe", json()) != recipe)
                throw std::runtime_error("Resume requires the same versioned training recipe and experimental build");
            if (state.schedule_state.value("dataset_id", "") != dataset_id || state.schedule_state.value("loss", "") != loss_name || state.schedule_state.value("lr_scale", 0.0) != lr_scale || state.schedule_state.value("ssim_weight", 0.0f) != ssim_weight)
                throw std::runtime_error("Resume dataset/loss/schedule does not match checkpoint");
            if (state.schedule_state.size() != 11 || state.random_state.size() != 1)
                throw std::runtime_error("Unsupported checkpoint schedule/RNG fields");
            iteration = state.iteration;
            const auto saved_count = [&](const char* name) {const auto& value=state.schedule_state.at(name);if(!value.is_number_unsigned())throw std::runtime_error("Checkpoint topology counters must be unsigned integers");return value.get<uint64_t>(); };
            initial_gaussians = saved_count("initial_gaussians");
            refine_windows = saved_count("refinement_windows");
            total_split = saved_count("total_split");
            total_pruned = saved_count("total_pruned");
            topology_changes = saved_count("topology_changes");
            topology_events = state.schedule_state.at("topology_events");
            if (!topology_events.is_array() || topology_events.size() != std::min<uint64_t>(100, topology_changes) || !initial_gaussians || initial_gaussians > 10'000'000 || refine_windows > iteration || topology_changes > refine_windows || total_split > 2'000'000'000'000ull || total_pruned > initial_gaussians + total_split || initial_gaussians + total_split - total_pruned != state.scene.size())
                throw std::runtime_error("Invalid checkpoint topology counters");
            if (strategy == "gradient-refine") {
                if (state.refinement_scores.size() != state.scene.size() || refine_windows != iteration / refine_every || state.scene.size() > refine_config.max_gaussians)
                    throw std::runtime_error("Resume refinement window state is missing or inconsistent");
                uint64_t previous = 0, previous_after = 0, logged_split = 0, logged_pruned = 0;
                for (const auto& event : topology_events) {
                    if (!event.is_object() || event.size() != 6 || event.value("stage", "") != "refine")
                        throw std::runtime_error("Invalid checkpoint topology event schema");
                    const auto count = [&](const char* key) {const auto& v=event.at(key);if(!v.is_number_unsigned())throw std::runtime_error("Invalid topology event integer");return v.get<uint64_t>();};
                    const auto at=count("iteration"), before=count("before"), after=count("after"), split=count("split"), pruned=count("pruned");
                    if (at <= previous || at > iteration || at % refine_every || !before || before > refine_config.max_gaussians || !after || after > refine_config.max_gaussians || split > before || pruned > before || before+split-pruned != after || (!split && !pruned) || (previous && before != previous_after))
                        throw std::runtime_error("Inconsistent checkpoint topology event");
                    if (!previous && topology_changes <= 100 && before != initial_gaussians)
                        throw std::runtime_error("Topology history has the wrong initial count");
                    previous=at;previous_after=after;logged_split+=split;logged_pruned+=pruned;
                }
                if ((!topology_events.empty() && previous_after != state.scene.size()) || logged_split > total_split || logged_pruned > total_pruned ||
                    (topology_changes <= 100 && (logged_split != total_split || logged_pruned != total_pruned)))
                    throw std::runtime_error("Topology history disagrees with saved totals");
            } else if (!state.refinement_scores.empty() || refine_windows || total_split || total_pruned || topology_changes || !topology_events.empty())
                throw std::runtime_error("Fixed-count checkpoint contains unexpected refinement state");
            const auto rng_text = state.random_state.at("mt19937_64").get<std::string>();
            if (rng_text.empty() || rng_text.size() > 65536)
                throw std::runtime_error("Invalid random generator state length");
            std::istringstream saved(rng_text);
            if (!(saved >> random))
                throw std::runtime_error("Invalid random generator state");
            saved >> std::ws;
            if (!saved.eof()) throw std::runtime_error("Trailing data in random generator state");
            std::ostringstream roundtrip; roundtrip << random;
            const auto begin = rng_text.find_first_not_of(" \t\r\n\f\v"), end = rng_text.find_last_not_of(" \t\r\n\f\v");
            if (begin == std::string::npos || roundtrip.str() != rng_text.substr(begin, end-begin+1))
                throw std::runtime_error("Random generator state does not round-trip in this executable");
        }
        if (inspection) {
            // All shared parser/dataset/camera/recipe/state checks above ran on
            // CPU; this branch cannot create Session, training outputs or jobs.
            std::cout << inspection->finish(*resumed, recipe, dataset_id).dump() << '\n';
            return 0;
        }
        auto& s = *session;
        Operations op(s);
        Regularization regularization(s);
        std::unique_ptr<Depth> depth;
        if (has_depth) depth = std::make_unique<Depth>(s);
        std::unique_ptr<Refinement> refinement;
        if (strategy == "gradient-refine") refinement = std::make_unique<Refinement>(s, op);
        if (resumed) {
            s.load(resumed->scene);
            for (const auto& [name, moments] : resumed->optimizer) {
                s.upload(s.buffers["m_" + name], moments.m);
                s.upload(s.buffers["v_" + name], moments.v);
            }
            if (refinement) s.upload(s.buffers["refinement_scores"], resumed->refinement_scores);
            resumed.reset();
        } else {
            s.load(lfs::mac_preview::read_ply(args.at("--seed-ply")));
            op.initialize_moments();
            initial_gaussians = s.scene.num_splats;
            if (refinement)
                refinement->initialize();
        }
        if (refinement && s.scene.num_splats > refine_config.max_gaussians)
            throw std::runtime_error("Seed/checkpoint exceeds requested refinement cap");
        if (iteration >= iterations)
            throw std::runtime_error("Requested total iterations do not extend the checkpoint");
        std::filesystem::create_directories(output);
        write_json(output / "capabilities.json", capabilities());
        std::signal(SIGINT, cancel);
        std::signal(SIGTERM, cancel);
        const auto start = std::chrono::steady_clock::now();
        auto checkpoint = [&] {Checkpoint state;state.scene=s.snapshot();state.iteration=iteration;for(auto name:kCheckpointGroups){std::string n(name);state.optimizer[n]={s.read(s.buffers.at("m_"+n)),s.read(s.buffers.at("v_"+n))};}
            if(refinement)state.refinement_scores=s.read(refinement->scores());
            std::ostringstream generator;generator<<random;state.random_state={{"mt19937_64",generator.str()}};state.schedule_state={{"dataset_id",dataset_id},{"loss",loss_name},{"lr_scale",lr_scale},{"ssim_weight",ssim_weight},{"recipe",recipe},{"initial_gaussians",initial_gaussians},{"refinement_windows",refine_windows},{"total_split",total_split},{"total_pruned",total_pruned},{"topology_changes",topology_changes},{"topology_events",topology_events}};
            save_checkpoint(output/"state.lfapple",state);return state.scene; };
        if (mask_config) s.upload(s.buffers["masked_cli_background"], std::vector<float>(background.begin(), background.end()));
        auto masked_loss_for = [&](const Frame& frame) -> Buffer<float>& {
            if (!mask_config) throw std::logic_error("Masked dispatch without admitted config");
            const auto& c = *mask_config;
            const masked_photometric::Shape shape{frame.height, frame.width};
            std::optional<mask::Plane> prepared, roi;
            if (frame.mask_dtype) prepared.emplace(mask::Plane{s.buffers.at(frame.mask_key), {frame.height, frame.width}, native_mask_dtype(*frame.mask_dtype)});
            if (!frame.roi_key.empty()) roi.emplace(mask::Plane{s.buffers.at(frame.roi_key), {frame.height, frame.width}});
            const bool bytes = !frame.uint8_key.empty();
            // One GPU composition/transpose/mask/photometric/adjoint operation.
            // Never pre-mask RGB, normalize UInt8 here, or add alpha again.
            return op.masked_loss({
                {s.scene.pixel_state, shape, masked_image_bridge::StateLayout::HWCAccumRGBRemainingT,
                 masked_image_bridge::StateExtent::RendererActivePrefix},
                {s.buffers.at(bytes ? frame.uint8_key : frame.key), shape,
                 bytes ? mask::DType::UInt8 : mask::DType::Float32, masked_photometric::Layout::HWC},
                {s.buffers.at("masked_cli_background")}, native_mask_mode(c.mode),
                prepared ? &*prepared : nullptr, roi ? &*roi : nullptr,
                {c.opacity_power, c.opacity_scale, c.alpha_weight}, {ssim_weight}});
        };
        auto evaluate = [&] {
            json values = json::array();
            for (auto index : holdout) {
                if (cancelled)
                    break;
                const auto& frame = frames[index];
                const auto uniforms = s.forward(frame.camera, frame.width, frame.height);
                auto& image_loss = op.loss(s.scene.pixel_state, s.buffers.at(frame.key), make_loss_push(frame.width * frame.height, LossMode::L2, background));
                const double mse = s.read(image_loss, 1)[0];
                if (!std::isfinite(mse) || mse < 0)
                    throw std::runtime_error("Invalid held-out MSE");
                auto& ssim_loss = op.ssim(s.scene.pixel_state, s.buffers.at(frame.key), make_ssim_push(frame.width, frame.height, background));
                const double ssim = 1.0 - s.read(ssim_loss, 1)[0];
                if (!std::isfinite(ssim))
                    throw std::runtime_error("Invalid held-out SSIM");
                json result = {{"frame", frame.name}, {"mse", mse}, {"psnr_db", mse > 0 ? json(-10 * std::log10(mse)) : json(nullptr)}, {"ssim", ssim}};
                if (depth) {
                    depth->forward(uniforms);
                    auto& dloss = depth->loss(s.buffers.at(frame.depth_key), nullptr, 1, MetricDepthLoss::Squared);
                    const double dmse = s.read(dloss, 1)[0];
                    const auto totals = s.read(s.buffers.at("depth_totals"), 2);
                    if (!std::isfinite(dmse) || dmse < 0 || !std::isfinite(totals[1]))
                        throw std::runtime_error("Invalid held-out depth metric");
                    result["depth_rmse_m"] = totals[1] > 0 ? json(std::sqrt(dmse)) : json(nullptr);
                    result["depth_matched_pixels"] = totals[1];
                    result["depth_target_valid_pixels"] = frame.depth_valid_pixels;
                    result["depth_coverage"] = totals[1] / double(frame.depth_valid_pixels);
                }
                values.push_back(result);
            }
            return values;
        };
        const auto before = evaluate();
        while (iteration < iterations && !cancelled) {
            const auto& frame = frames[training[random() % training.size()]];
            auto uniforms = s.forward(frame.camera, frame.width, frame.height);
            auto push = make_loss_push(frame.width * frame.height, loss_name == "l1" ? LossMode::L1 : LossMode::L2, {0, 0, 0});
            const bool mixed = loss_name == "l1-ssim" && ssim_weight > 0;
            const auto rgb_mode = loss_name == "l2" ? LossMode::L2 : LossMode::L1;
            push = make_loss_push(frame.width * frame.height, rgb_mode, {0, 0, 0});
            const auto mix = make_photometric_ssim_push(frame.width, frame.height, {0, 0, 0}, ssim_weight);
            auto& loss = mask_config ? masked_loss_for(frame) : mixed
                             ? (!frame.uint8_key.empty() ? op.ssim_uint8(s.scene.pixel_state, s.buffers.at(frame.uint8_key), mix)
                                                         : op.ssim(s.scene.pixel_state, s.buffers.at(frame.key), mix))
                         : rgb_mode == LossMode::L1 && !frame.uint8_key.empty()
                             ? op.loss_uint8(s.scene.pixel_state, s.buffers.at(frame.uint8_key), push)
                             : op.loss(s.scene.pixel_state, s.buffers.at(frame.key), push);
            Buffer<float>* depth_loss = nullptr;
            if (depth && depth_weight > 0) {
                depth->forward(uniforms);
                depth_loss = &depth->loss(s.buffers.at(frame.depth_key), nullptr, depth_weight);
            }
            op.backward(uniforms, depth_weight > 0 ? depth.get() : nullptr);
            const auto penalties = regularization.apply(scale_reg, opacity_reg);
            std::vector<const Buffer<float>*> tensors{&loss, &penalties.scale, &penalties.opacity};
            if (depth_loss)
                tensors.push_back(depth_loss);
            for (auto name : kCheckpointGroups)
                tensors.push_back(&op.gradient(std::string(name)));
            op.require_finite(tensors);
            if (refinement)
                refinement->accumulate(frame.width, frame.height);
            op.optimize(iteration + 1, rates);
            ++iteration;
            if (refinement && iteration % refine_every == 0) {
                const auto change = refinement->apply(refine_config);
                ++refine_windows;
                total_split += change.split;
                total_pruned += change.pruned;
                const json event = {{"stage", "refine"}, {"iteration", iteration}, {"before", change.before}, {"after", change.after}, {"split", change.split}, {"pruned", change.pruned}};
                if (change.split || change.pruned) {
                    ++topology_changes;
                    topology_events.push_back(event);
                    if (topology_events.size() > 100)
                        topology_events.erase(topology_events.begin());
                }
                std::cout << event.dump() << std::endl;
            }
            if (iteration == 1 || iteration % 10 == 0 || iteration == iterations) {
                const double rgb_value = s.read(loss, 1)[0];
                const double depth_value = depth_loss ? s.read(*depth_loss, 1)[0] : 0;
                const double scale_value = s.read(penalties.scale, 1)[0], opacity_value = s.read(penalties.opacity, 1)[0];
                json progress{{"stage", "train"}, {"iteration", iteration}, {"total", iterations}, {"frame", frame.name}, {"loss", rgb_value + depth_value + scale_value + opacity_value}, {"rgbLoss", rgb_value}, {"depthLoss", depth_value}, {"scaleRegularizationLoss", scale_value}, {"opacityRegularizationLoss", opacity_value}, {"gaussians", s.scene.num_splats}, {"peakBufferBytes", s.peak_bytes()}};
                if (mask_config) { progress["maskedLoss"] = rgb_value; progress["rgbLoss"] = nullptr; progress["lossScope"] = "coupled-photometric-plus-auxiliary-alpha"; }
                std::cout << progress.dump() << std::endl;
            }
        }
        auto model = checkpoint();
        auto finish_cancel = [&] {std::filesystem::remove(output/"trained.ply");write_json(output/"report.json",{{"status","cancelled"},{"iteration",iteration},{"checkpoint","state.lfapple"}});std::cout<<json{{"status","cancelled"},{"iteration",iteration}}.dump()<<'\n';return 130; };
        if (cancelled)
            return finish_cancel();
        std::cout << json{{"stage", "evaluate"}, {"phase", "final"}, {"frames", holdout.size()}}.dump() << std::endl;
        const auto after = evaluate();
        if (cancelled)
            return finish_cancel();
        std::cout << json{{"stage", "export"}, {"gaussians", model.size()}}.dump() << std::endl;
        if (!write_ply(output / "trained.ply", model) || cancelled)
            return finish_cancel();
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        json report = {{"status", "experimental-complete"}, {"fullParity", false}, {"artifactVerified", true}, {"gaussians", model.size()}, {"iteration", iteration}, {"datasetId", dataset_id}, {"device", s.device_name()}, {"buildIdentity", LFS_MAC_TRAINING_BUILD_ID}, {"seconds", elapsed}, {"peakBufferBytes", s.peak_bytes()}, {"bufferBudgetBytes", budget_mib * 1024 * 1024}, {"heldoutBefore", before}, {"heldoutAfter", after}, {"ssimEvaluation", "fp32/full-image/11x11/zero-pad"}, {"depthMetrics", depth ? json{{"representation", "expected-camera-z"}, {"units", "m"}, {"weight", depth_weight}, {"cudaParityQualified", false}} : json(nullptr)}, {"depthWeight", depth_weight}, {"regularization", regularization_config}, {"strategy", strategy}, {"optimizer", "dense-fp32"}, {"loss", loss_name}, {"ssimWeight", ssim_weight}, {"initialGaussians", initial_gaussians}, {"refinement", refinement_config}, {"refinementWindows", refine_windows}, {"totalSplit", total_split}, {"totalPruned", total_pruned}, {"topologyChanges", topology_changes}, {"topologyEvents", topology_events}, {"topologyEventsTruncated", topology_changes > topology_events.size()}};
        if (cancelled)
            return finish_cancel();
        if (mask_config) {
            report["maskedLossRecipe"] = recipe.at("masked_loss");
            report["heldoutEvaluationScope"] = "unmasked-full-image-with-recipe-background";
            report["maskedCLIQualified"] = false;
            report["continuationSupported"] = false;
        }
        write_json(output / "report.json", report);
        std::cout << report.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << json{{"status", "failed"}, {"message", error.what()}}.dump() << '\n';
        return 2;
    }
}
