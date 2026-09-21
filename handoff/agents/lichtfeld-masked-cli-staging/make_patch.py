#!/usr/bin/env python3
"""Offline patch generation against the immutable reviewed trainer snapshot."""
from pathlib import Path
import difflib, subprocess
ROOT=Path(__file__).resolve().parent
old=(ROOT/'base/train_main.cpp').read_text()
s=old

def change(a,b):
    global s
    assert s.count(a)==1, ('anchor is not unique',a[:100],s.count(a))
    s=s.replace(a,b)

change('#include "operations.hpp"','#include "operations.hpp"\n#include "masked_cli.hpp"')
change('std::string name, key, split, uint8_key, depth_key;', 'std::string name, key, split, uint8_key, depth_key, mask_key, roi_key;\n        std::optional<masked_cli::DType> mask_dtype;')
change('    bool write_ply(', '''    mask::Mode native_mask_mode(masked_cli::Mode m) {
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
    bool write_ply(''')
change('This experimental gradient policy is not MRNF/MCMC/IGS parity.\\n',
       'This experimental gradient policy is not MRNF/MCMC/IGS parity.\\nStaged masked dataset v2: --mask-mode none|segment|ignore|segment-and-ignore|alpha-consistent [--mask-opacity-power 2] [--mask-opacity-scale 1] [--mask-alpha-weight 10] [--mask-background r,g,b]. Fixed-count L1/coupled SSIM only; no masked resume or depth/regularizer combination yet.\\n')
change(' && key != "--opacity-reg")',' && key != "--opacity-reg" && !masked_cli::is_option(key))')
change('        double lr_scale = 1;', '''        const auto mask_config = masked_cli::parse(args);
        masked_cli::admit(mask_config, loss_name, ssim_weight, strategy, depth_weight,
                          scale_reg, opacity_reg, args.contains("--resume"), bool(inspection));
        const std::array<float, 3> background = mask_config ? mask_config->background : std::array<float, 3>{0, 0, 0};
        double lr_scale = 1;''')
change('''        if (manifest.at("schema_version") != 1 || manifest.at("kind") != "lichtfeld-apple-experimental-rgb")
            throw std::runtime_error("Unsupported dataset manifest");''', '''        // Exact new manifest/plane contract is CPU-admitted before Session.
        // Callback uses the existing descriptor/path-stable no-links reader.
        // Masked inspection/resume is refused above: the v1 proof inventory
        // deliberately cannot authorize these new inputs yet.
        auto masked_frames = masked_cli::load(manifest, manifest_path, mask_config, read_input, input_sha256);''')
change('''            if (f.split == "train")
                training.push_back(frames.size());''', '''            if (mask_config) {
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
                training.push_back(frames.size());''')
line=next(x for x in s.splitlines() if x.startswith('        const json recipe = '))
assert line.endswith('};')
change(line,line.replace('const json recipe = {','const json recipe = masked_cli::recipe(json{')[:-1]+', mask_config);')
change('''        auto evaluate = [&] {''','''        if (mask_config) s.upload(s.buffers["masked_cli_background"], std::vector<float>(background.begin(), background.end()));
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
        auto evaluate = [&] {''')
change('make_loss_push(frame.width * frame.height, LossMode::L2, {0, 0, 0})',
       'make_loss_push(frame.width * frame.height, LossMode::L2, background)')
change('make_ssim_push(frame.width, frame.height, {0, 0, 0})',
       'make_ssim_push(frame.width, frame.height, background)')
change('''            auto& loss = mixed
''','''            auto& loss = mask_config ? masked_loss_for(frame) : mixed
''')

progress=next(x for x in s.splitlines() if x.startswith('                std::cout << json{{"stage", "train"}'))
replacement=progress.replace('std::cout << json{','json progress{').replace('.dump() << std::endl;', ';')
replacement+='\n                if (mask_config) { progress["maskedLoss"] = rgb_value; progress["rgbLoss"] = nullptr; progress["lossScope"] = "coupled-photometric-plus-auxiliary-alpha"; }\n                std::cout << progress.dump() << std::endl;'
change(progress,replacement)

change('        const json report = {{"status", "experimental-complete"}', '        json report = {{"status", "experimental-complete"}')
change('''        write_json(output / "report.json", report);''','''        if (mask_config) {
            report["maskedLossRecipe"] = recipe.at("masked_loss");
            report["heldoutEvaluationScope"] = "unmasked-full-image-with-recipe-background";
            report["maskedCLIQualified"] = false;
            report["continuationSupported"] = false;
        }
        write_json(output / "report.json", report);''')
(ROOT/'candidate/src/training/vulkan').mkdir(parents=True,exist_ok=True)
(ROOT/'candidate/src/training/vulkan/train_main.cpp').write_text(s)
patch=''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/src/training/vulkan/train_main.cpp',tofile='b/src/training/vulkan/train_main.cpp',n=4))
for f in sorted((ROOT/'new').rglob('*')):
    if f.is_file():
        rel=f.relative_to(ROOT/'new').as_posix()
        result=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',rel],cwd=ROOT/'new',text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
        assert result.returncode == 1 and not result.stderr, (rel,result.returncode,result.stderr)
        patch += result.stdout
(ROOT/'patches/masked-cli.patch').write_text(patch)
print('Generated focused trainer diff plus new files; no fork writes.')
