/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "primitive_normal.hpp"
#include <array>
#include <bit>
#include <type_traits>

namespace lfs::training::vulkan::primitive_normal {
namespace {
struct Push { uint32_t primitives, groups, mode, reserved; };
static_assert(sizeof(Push) == 16 && alignof(Push) == 4 && std::is_standard_layout_v<Push>);
static_assert(offsetof(Push, primitives) == 0 && offsetof(Push, groups) == 4 &&
              offsetof(Push, mode) == 8 && offsetof(Push, reserved) == 12);
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
Binding rd(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeRead}; }
Binding wr(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeWrite}; }
Binding rw(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeReadWrite}; }
void idle(Session& s) {
    if (s.pipeline.isCommandBatchInProgress()) throw std::logic_error("Primitive normal cannot nest in a GPU batch");
}
void extent(Session& s, const Buffer<float>& b, size_t words) {
    VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(s.context.physical, &p);
    const auto& v = b.deviceBuffer;
    if (v.buffer == VK_NULL_HANDLE || v.size != words*4 || v.size > v.capacity ||
        !v.hasValidViewBounds() || !v.containsRange(0, words*4) || words*4 > p.limits.maxStorageBufferRange ||
        v.offset % std::max<VkDeviceSize>(4, p.limits.minStorageBufferOffsetAlignment))
        throw std::invalid_argument("Primitive normal requires exact aligned live buffer extents");
}
void no_alias(const Buffer<float>& out, const Buffer<float>& in) {
    if (&out == &in || out.deviceBuffer.buffer == in.deviceBuffer.buffer)
        throw std::invalid_argument("Primitive normal output alias (including disjoint same-buffer views) is unsupported");
}
void validate(Session& s, Inputs in, const Sizes& z, Buffer<float>& out, size_t words) {
    extent(s, in.raw_scales, z.n3); extent(s, in.raw_quaternions, z.n4);
    extent(s, in.world_positions, z.n3); extent(s, in.touched_tiles, z.tiles);
    extent(s, in.world_to_camera, 12); extent(s, in.camera_position, 3); extent(s, out, words);
    for (const auto* input : {&in.raw_scales, &in.raw_quaternions, &in.world_positions,
                             &in.touched_tiles, &in.world_to_camera, &in.camera_position}) no_alias(out, *input);
}
struct Temporary {
    Session& s; std::vector<std::unique_ptr<Buffer<float>>> buffers;
    explicit Temporary(Session& session) : s(session) {}
    ~Temporary() { s.pipeline.cancelCommandBatch(); for (auto& b : buffers) s.pipeline.destroyBuffer(b->deviceBuffer); }
    Buffer<float>& add(size_t words) {
        buffers.push_back(std::make_unique<Buffer<float>>()); auto& b = *buffers.back();
        s.pipeline.resizeDeviceBuffer(b, words, false); return b;
    }
};
void publish(Session& s, Buffer<float>& result, Buffer<float>& status, Buffer<float>& out) {
    const uint32_t flags = std::bit_cast<uint32_t>(s.read(status, 1)[0]);
    if (flags) throw std::runtime_error("Primitive normal refused input/arithmetic/visibility state (flags=" +
                                        std::to_string(flags) + "); caller output unchanged");
    using lfs::rendering::vulkan::DeclaredAccess;
    DeviceGuard batch(&s.pipeline);
    const std::array<DeclaredAccess, 2> access{{{&result.deviceBuffer, Access::TransferRead}, {&out.deviceBuffer, Access::TransferWrite}}};
    s.pipeline.planTransfer(access);
    const VkBufferCopy region{result.deviceBuffer.offset, out.deviceBuffer.offset, out.deviceBuffer.size};
    vkCmdCopyBuffer(s.pipeline.activeCommandBuffer(), result.deviceBuffer.buffer, out.deviceBuffer.buffer, 1, &region);
}
std::vector<Binding> bindings(Inputs in) {
    return {rd(in.raw_scales), rd(in.raw_quaternions), rd(in.world_positions), rd(in.touched_tiles),
            rd(in.world_to_camera), rd(in.camera_position)};
}
} // namespace
Foundation::Foundation(Session& session, const std::filesystem::path& directory) : s(session) {
    idle(s);
    s.pipeline.kernel("primitive_normal_forward", directory / "primitive_normal_forward.spv", 9);
    s.pipeline.kernel("primitive_normal_backward", directory / "primitive_normal_backward.spv", 11);
}
void Foundation::forward(Inputs in, Buffer<float>& out, Limits limits) {
    idle(s); const auto z = sizes(in.description); validate_budget(z.forward_bytes, limits);
    validate(s, in, z, out, z.n3);
    Temporary tmp(s); auto& result = tmp.add(z.n3); auto& status = tmp.add(1); s.clear(status, 1);
    const Push push{uint32_t(in.description.primitives), z.groups, 0, 0};
    auto b = bindings(in); b.insert(b.end(), {rd(out), wr(result), rw(status)});
    { DeviceGuard batch(&s.pipeline); s.pipeline.dispatch("primitive_normal_forward", {{size_t(z.groups)*256, 256}}, &push, sizeof(push), b); }
    publish(s, result, status, out);
}
void Foundation::backward(Inputs in, const Buffer<float>& g_normal, AdjointMode mode,
                          Buffer<float>& out, const Buffer<float>* other_dR, Limits limits) {
    idle(s); const auto z = sizes(in.description); validate_mode(mode, other_dR != nullptr); validate_budget(z.backward_bytes, limits);
    validate(s, in, z, out, z.n4); extent(s, g_normal, z.n3); no_alias(out, g_normal);
    if (other_dR) { extent(s, *other_dR, z.n9); no_alias(out, *other_dR); }
    Temporary tmp(s); auto& result = tmp.add(z.n4); auto& status = tmp.add(1); auto& dummy = tmp.add(1); s.clear(status, 1);
    const Push push{uint32_t(in.description.primitives), z.groups, uint32_t(mode), 0};
    auto b = bindings(in); b.insert(b.end(), {rd(g_normal), rd(other_dR ? *other_dR : dummy), rd(out), wr(result), rw(status)});
    { DeviceGuard batch(&s.pipeline); s.pipeline.dispatch("primitive_normal_backward", {{size_t(z.groups)*256, 256}}, &push, sizeof(push), b); }
    publish(s, result, status, out);
}
} // namespace lfs::training::vulkan::primitive_normal
