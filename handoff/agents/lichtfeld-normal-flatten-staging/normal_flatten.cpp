/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "normal_flatten.hpp"
#include <array>
#include <bit>
#include <type_traits>

namespace lfs::training::vulkan::normal_flatten {
namespace {
struct Push { uint32_t primitives, groups, elements; float weight; };
static_assert(sizeof(Push) == 16 && alignof(Push) == 4 && std::is_standard_layout_v<Push>);
static_assert(offsetof(Push, primitives) == 0 && offsetof(Push, groups) == 4 &&
              offsetof(Push, elements) == 8 && offsetof(Push, weight) == 12);
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);
void idle(Session& s) {
    if (s.pipeline.isCommandBatchInProgress())
        throw std::logic_error("Flatten cannot nest in a GPU batch");
}
void extent(Session& s, const Buffer<float>& b, size_t elements) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(s.context.physical, &p);
    const auto& v = b.deviceBuffer;
    const size_t bytes = elements * 4;
    if (v.buffer == VK_NULL_HANDLE || v.size != bytes || v.size > v.capacity ||
        !v.hasValidViewBounds() || !v.containsRange(0, bytes) ||
        bytes > p.limits.maxStorageBufferRange ||
        v.offset % std::max<VkDeviceSize>(4, p.limits.minStorageBufferOffsetAlignment))
        throw std::invalid_argument("Flatten requires exact aligned live Float32 buffer extents");
}
struct Temporary {
    Session& s;
    std::vector<std::unique_ptr<Buffer<float>>> buffers;
    explicit Temporary(Session& session) : s(session) {}
    ~Temporary() {
        s.pipeline.cancelCommandBatch();
        for (auto& b : buffers) s.pipeline.destroyBuffer(b->deviceBuffer);
    }
    Buffer<float>& add(size_t elements) {
        buffers.push_back(std::make_unique<Buffer<float>>());
        auto& b = *buffers.back();
        s.pipeline.resizeDeviceBuffer(b, elements, false);
        return b;
    }
};
void copy(Session& s, const Buffer<float>& a, Buffer<float>& b) {
    using lfs::rendering::vulkan::DeclaredAccess;
    const std::array<DeclaredAccess, 2> access{{
        {&a.deviceBuffer, Access::TransferRead}, {&b.deviceBuffer, Access::TransferWrite}}};
    s.pipeline.planTransfer(access);
    const VkBufferCopy region{a.deviceBuffer.offset, b.deviceBuffer.offset, b.deviceBuffer.size};
    vkCmdCopyBuffer(s.pipeline.activeCommandBuffer(), a.deviceBuffer.buffer, b.deviceBuffer.buffer, 1, &region);
}
} // namespace
Foundation::Foundation(Session& session, const std::filesystem::path& directory) : s(session) {
    idle(s);
    s.pipeline.kernel("normal_flatten_add", directory / "normal_flatten_add.spv", 4);
}
void Foundation::add(Input in, Options options, Buffer<float>& gradient) {
    idle(s);
    const auto z = sizes(in.shape);
    validate_options(options, z);
    if (in.layout != Layout::PrimitiveMajor || in.space != ScaleSpace::RawLog)
        throw std::invalid_argument("Flatten requires contiguous primitive-major RAW LOG scales");
    extent(s, in.raw_scales, z.elements);
    extent(s, gradient, z.elements);
    if (&in.raw_scales == &gradient || in.raw_scales.deviceBuffer.buffer == gradient.deviceBuffer.buffer)
        throw std::invalid_argument("Flatten raw/gradient alias, including disjoint same-buffer views, is unsupported");
    if (options.weight <= 0) return;

    Temporary temporary(s);
    auto& result = temporary.add(z.elements);
    auto& status = temporary.add(1);
    s.clear(status, 1);
    const Push push{uint32_t(in.shape.primitives), z.groups, uint32_t(z.elements), options.weight};
    {
        DeviceGuard batch(&s.pipeline);
        s.pipeline.dispatch("normal_flatten_add", {{size_t(z.groups) * 256, 256}}, &push, sizeof(push), {
            {in.raw_scales.deviceBuffer, Access::ComputeRead},
            {gradient.deviceBuffer, Access::ComputeRead},
            {result.deviceBuffer, Access::ComputeWrite},
            {status.deviceBuffer, Access::ComputeReadWrite}});
    }
    const uint32_t flags = std::bit_cast<uint32_t>(s.read(status, 1)[0]);
    if (flags)
        throw std::runtime_error("Flatten refused nonfinite/unsupported subnormal/arithmetic state (flags=" +
                                 std::to_string(flags) + "); caller gradient unchanged");
    { DeviceGuard batch(&s.pipeline); copy(s, result, gradient); }
}
} // namespace lfs::training::vulkan::normal_flatten
