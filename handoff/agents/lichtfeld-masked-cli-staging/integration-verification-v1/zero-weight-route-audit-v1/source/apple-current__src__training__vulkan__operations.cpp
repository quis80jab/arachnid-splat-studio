/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "operations.hpp"
#include "depth.hpp"
#include <array>
#include <bit>
#include <limits>
#include <set>

namespace lfs::training::vulkan {
    namespace {
        void bounds(const Buffer<float>& b, size_t count) {
            if (!count || b.deviceSize() < count)
                throw std::invalid_argument("Training tensor is smaller than its declared operation");
        }
        Binding read_binding(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeRead}; }
        Binding write_binding(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeWrite}; }
        Binding rw_binding(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeReadWrite}; }
        void reject_loss_workspace_alias(const Session& s, const Buffer<float>& state, const Buffer<float>& target) {
            for (const auto* name : {"pixel_loss", "image_gradient", "loss_reduce_a", "loss_reduce_b", "loss_scalar",
                                     "ssim_horizontal", "ssim_partials", "ssim_transposed", "ssim_map"}) {
                auto found = s.buffers.find(name);
                if (found == s.buffers.end())
                    continue;
                const auto& workspace = found->second;
                for (const auto* input : {&state, &target})
                    if (input == &workspace || (input->deviceBuffer.buffer != VK_NULL_HANDLE && input->deviceBuffer.buffer == workspace.deviceBuffer.buffer))
                        throw std::invalid_argument("Loss input aliases private workspace");
            }
        }
    } // namespace
    Operations::Operations(Session& session) : s(session) {
        const std::filesystem::path root = LFS_TRAINING_SHADER_ROOT;
        s.pipeline.kernel("validate", root / "validate.spv", 2);
        s.pipeline.kernel("loss", root / "loss.spv", 4);
        s.pipeline.kernel("reduce", root / "reduce.spv", 4);
        s.pipeline.kernel("adam", root / "adam.spv", 6);
        for (const auto* name : {"ssim_horizontal", "ssim_forward", "ssim_backward_horizontal", "ssim_backward"})
            s.pipeline.kernel(name, root / (std::string(name) + ".spv"), 8);
        s.pipeline.kernel("raster_backward", s.shader_root / "generated/rasterize_backward.spv", 11);
        s.pipeline.kernel("projection_backward", s.shader_root / "generated/projection_backward.spv", 16);
    }
    Buffer<float>& Operations::loss(const Buffer<float>& state, const Buffer<float>& target, const LossPush& push) {
        validate_loss_push(push);
        const size_t n = push.element_count;
        bounds(state, 4 * n);
        bounds(target, push.target_format == static_cast<uint32_t>(LossTargetFormat::Uint8)
                           ? (3 * n + 3) / 4 : 3 * n);
        reject_loss_workspace_alias(s, state, target);
        auto& per_pixel = s.scratch("pixel_loss", n);
        auto& image_grad = s.scratch("image_gradient", 4 * n);
        // All scratch allocations precede the dispatches that use them.
        s.scratch("loss_reduce_a", optimizer_workgroups(push.element_count));
        s.scratch("loss_reduce_b", std::max(1u, optimizer_workgroups(optimizer_workgroups(push.element_count))));
        auto& result = s.scratch("loss_scalar", 1);
        DeviceGuard batch(&s.pipeline);
        s.pipeline.dispatch("loss", {{n, 256}}, &push, sizeof(push),
                            {read_binding(state), read_binding(target), write_binding(per_pixel), write_binding(image_grad)});
        const Buffer<float>* input = &per_pixel;
        uint32_t count = push.element_count;
        bool a = true;
        do {
            auto reduce = push;
            reduce.element_count = count;
            const uint32_t output_count = optimizer_workgroups(count);
            auto& output = output_count == 1 ? result : s.buffers.at(a ? "loss_reduce_a" : "loss_reduce_b");
            s.pipeline.dispatch("reduce", {{count, 256}}, &reduce, sizeof(reduce),
                                {read_binding(*input), read_binding(s.buffers.at("dummy")), write_binding(output), write_binding(image_grad)});
            input = &output;
            count = output_count;
            a = !a;
        } while (count > 1);
        return result;
    }
    Buffer<float>& Operations::loss_uint8(const Buffer<float>& state, const Buffer<float>& packed_target, const LossPush& push) {
        validate_loss_push(push);
        auto native = push;
        native.target_format = static_cast<uint32_t>(LossTargetFormat::Uint8);
        return loss(state, packed_target, native);
    }
    Buffer<float>& Operations::ssim(const Buffer<float>& state, const Buffer<float>& target, const SsimPush& push) {
        validate_ssim_push(push);
        const uint32_t n = push.width * push.height;
        bounds(state, 4 * size_t(n));
        bounds(target, ssim_buffer_floats(push).target_rgb);
        reject_loss_workspace_alias(s, state, target);
        if (push.flags & SsimAdd) {
            if (!s.buffers.contains("pixel_loss") || !s.buffers.contains("image_gradient"))
                throw std::invalid_argument("Additive SSIM requires initialized loss and image gradient");
            if (s.buffers.at("pixel_loss").deviceSize() != n || s.buffers.at("image_gradient").deviceSize() != 4 * size_t(n))
                throw std::invalid_argument("Additive SSIM requires seed dimensions to match exactly");
        }
        auto& horizontal = s.scratch("ssim_horizontal", 15 * size_t(n));
        auto& partials = s.scratch("ssim_partials", 9 * size_t(n));
        auto& transposed = s.scratch("ssim_transposed", 9 * size_t(n));
        auto& pixels = s.scratch("pixel_loss", n);
        auto& image_grad = s.scratch("image_gradient", 4 * size_t(n));
        auto& map = s.scratch("ssim_map", n);
        s.scratch("loss_reduce_a", optimizer_workgroups(n));
        s.scratch("loss_reduce_b", std::max(1u, optimizer_workgroups(optimizer_workgroups(n))));
        auto& result = s.scratch("loss_scalar", 1);
        DeviceGuard batch(&s.pipeline);
        const std::vector<Binding> bindings{read_binding(state), read_binding(target), rw_binding(horizontal),
                                            rw_binding(partials), rw_binding(transposed), rw_binding(pixels), rw_binding(image_grad), rw_binding(map)};
        for (const auto* name : {"ssim_horizontal", "ssim_forward", "ssim_backward_horizontal", "ssim_backward"})
            s.pipeline.dispatch(name, {{push.width, 16}, {push.height, 16}}, &push, sizeof(push), bindings);
        const Buffer<float>* input = &pixels;
        uint32_t count = n;
        bool a = true;
        do {
            auto reduce = make_loss_push(count, LossMode::L1, {0, 0, 0});
            const uint32_t output_count = optimizer_workgroups(count);
            auto& output = output_count == 1 ? result : s.buffers.at(a ? "loss_reduce_a" : "loss_reduce_b");
            s.pipeline.dispatch("reduce", {{count, 256}}, &reduce, sizeof(reduce),
                                {read_binding(*input), read_binding(s.buffers.at("dummy")), write_binding(output), write_binding(image_grad)});
            input = &output;
            count = output_count;
            a = !a;
        } while (count > 1);
        return result;
    }
    Buffer<float>& Operations::ssim_uint8(const Buffer<float>& state, const Buffer<float>& packed_target, const SsimPush& push) {
        validate_ssim_push(push);
        auto native = push;
        native.target_format = static_cast<uint32_t>(LossTargetFormat::Uint8);
        return ssim(state, packed_target, native);
    }
    Buffer<float>& Operations::masked_loss(const MaskedLossRequest& request) {
        MaskedLossOperation::validate_request(request);
        if (!masked_)
            masked_ = std::make_unique<MaskedLossOperation>(s);
        return masked_->evaluate(request);
    }
    void Operations::adam(Buffer<float>& p, Buffer<float>& m, Buffer<float>& v, Buffer<float>& g,
                          const AdamPush& push, const Buffer<float>* rates, const Buffer<float>* mask) {
        validate_adam_push(push);
        if (!push.element_count)
            return;
        const size_t count = size_t(push.element_offset) + push.element_count;
        bounds(p, count);
        bounds(m, count);
        bounds(v, count);
        bounds(g, count);
        if (push.flags & AdamPerComponentLearningRate) {
            if (!rates)
                throw std::invalid_argument("Missing Adam component rates");
            bounds(*rates, count);
        }
        if (push.flags & AdamUseUpdateMask) {
            if (!mask)
                throw std::invalid_argument("Missing Adam update mask");
            bounds(*mask, count);
        }
        std::set<VkBuffer> distinct{p.deviceBuffer.buffer, m.deviceBuffer.buffer, v.deviceBuffer.buffer, g.deviceBuffer.buffer};
        if (distinct.size() != 4)
            throw std::invalid_argument("Adam live tensors must not alias");
        if (rates && (push.flags & AdamPerComponentLearningRate) && !distinct.insert(rates->deviceBuffer.buffer).second)
            throw std::invalid_argument("Adam rates alias another tensor");
        if (mask && (push.flags & AdamUseUpdateMask) && !distinct.insert(mask->deviceBuffer.buffer).second)
            throw std::invalid_argument("Adam mask aliases another tensor");
        const auto& dummy = s.buffers.at("dummy");
        DeviceGuard batch(&s.pipeline);
        s.pipeline.dispatch("adam", {{push.element_count, 256}}, &push, sizeof(push),
                            {rw_binding(p), rw_binding(m), rw_binding(v), rw_binding(g), read_binding(rates ? *rates : dummy), read_binding(mask ? *mask : dummy)});
    }
    void Operations::require_finite(const std::vector<const Buffer<float>*>& tensors) {
        auto& flag = s.scratch("invalid_count", 1);
        s.clear(flag, 1);
        {
            DeviceGuard batch(&s.pipeline);
            for (const auto* tensor : tensors)
                for (size_t offset = 0; offset < tensor->deviceSize(); offset += kOptimizerMaxElements) {
                    const std::array<uint32_t, 2> push{static_cast<uint32_t>(std::min<size_t>(kOptimizerMaxElements, tensor->deviceSize() - offset)), static_cast<uint32_t>(offset)};
                    s.pipeline.dispatch("validate", {{push[0], 256}}, push.data(), sizeof(push), {read_binding(*tensor), rw_binding(flag)});
                }
        }
        if (std::bit_cast<uint32_t>(s.read(flag, 1)[0]))
            throw std::runtime_error("GPU training produced a nonfinite tensor; refusing optimizer/artifact completion");
    }
    Buffer<float>& Operations::gradient(const std::string& name) { return s.buffers.at("grad_" + name); }
    void Operations::backward(const VulkanGSRendererUniforms& u, Depth* depth) {
        if (u.camera_model || u.step || u.lod_enabled || u.depth_wave || u.num_splats != s.scene.num_splats)
            throw std::invalid_argument("Experimental backward supports one untransformed pinhole depth wave only");
        auto& b = s.scene;
        const auto n = b.num_splats;
        auto& xy = s.scratch("grad_xy", 2 * n);
        auto& cov = s.scratch("grad_cov", 4 * n);
        auto& rgb = s.scratch("grad_rgb", 3 * n);
        auto& xyz = s.scratch("grad_xyz", 3 * n);
        auto& sh0 = s.scratch("grad_sh0", 3 * n);
        auto& shN = s.scratch("grad_shN", b.shN.deviceSize());
        auto& rotation = s.scratch("grad_rotation", 4 * n);
        auto& scaling = s.scratch("grad_scaling", 3 * n);
        auto& opacity = s.scratch("grad_opacity", n);
        bounds(s.buffers.at("image_gradient"), size_t(u.image_width) * u.image_height * 4);
        DeviceGuard batch(&s.pipeline);
        s.clear(xy, 2 * n);
        s.clear(cov, 4 * n);
        s.clear(rgb, 3 * n);
        s.clear(shN, b.shN.deviceSize());
        s.pipeline.dispatch("raster_backward", {{u.image_width, 16}, {u.image_height, 16}}, &u, sizeof(u), {{b.sorted_gauss_idx().deviceBuffer, Access::ComputeRead}, {b.tile_ranges.deviceBuffer, Access::ComputeRead}, read_binding(b.xy_vs), read_binding(b.inv_cov_vs_opacity), read_binding(b.rgb), read_binding(b.pixel_state), {b.n_contributors.deviceBuffer, Access::ComputeRead}, read_binding(s.buffers.at("image_gradient")), rw_binding(xy), rw_binding(cov), rw_binding(rgb)});
        if (depth)
            depth->backward(u);
        s.pipeline.dispatch("projection_backward", {{n, 32}}, &u, sizeof(u), {read_binding(b.xyz_ws), read_binding(b.sh0), read_binding(b.shN), read_binding(b.rotations), read_binding(b.scaling_raw), read_binding(b.opacity_raw), {b.tiles_touched.deviceBuffer, Access::ComputeRead}, read_binding(xy), read_binding(cov), read_binding(rgb), write_binding(xyz), write_binding(sh0), write_binding(shN), write_binding(rotation), write_binding(scaling), write_binding(opacity)});
        if (depth)
            depth->add_position_gradient(u);
    }
    void Operations::initialize_moments() {
        auto& b = s.scene;
        const std::array<std::pair<const char*, Buffer<float>*>, 6> groups{{{"xyz", &b.xyz_ws}, {"sh0", &b.sh0}, {"shN", &b.shN}, {"scaling", &b.scaling_raw}, {"rotation", &b.rotations}, {"opacity", &b.opacity_raw}}};
        for (const auto& [name, buffer] : groups) {
            s.clear(s.buffers[std::string("m_") + name], buffer->deviceSize());
            s.clear(s.buffers[std::string("v_") + name], buffer->deviceSize());
        }
    }
    void Operations::optimize(std::uint64_t step, const std::array<double, 6>& rates) {
        auto& b = s.scene;
        const std::array<std::pair<const char*, Buffer<float>*>, 6> groups{{{"xyz", &b.xyz_ws}, {"sh0", &b.sh0}, {"shN", &b.shN}, {"scaling", &b.scaling_raw}, {"rotation", &b.rotations}, {"opacity", &b.opacity_raw}}};
        DeviceGuard batch(&s.pipeline);
        for (size_t k = 0; k < groups.size(); ++k) {
            const auto& [name, buffer] = groups[k];
            for (size_t offset = 0; offset < buffer->deviceSize(); offset += kOptimizerMaxElements) {
                const auto count = std::min<size_t>(kOptimizerMaxElements, buffer->deviceSize() - offset);
                const auto push = make_adam_push(count, offset, rates[k], step);
                adam(*buffer, s.buffers.at(std::string("m_") + name), s.buffers.at(std::string("v_") + name), gradient(name), push);
            }
        }
    }
} // namespace lfs::training::vulkan
