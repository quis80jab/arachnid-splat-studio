/* SPDX-License-Identifier: GPL-3.0-or-later */
// TEST-ONLY long-double objective; no production CPU arithmetic fallback.
#include "normal_flatten.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using namespace lfs::training::vulkan;
namespace nf = lfs::training::vulkan::normal_flatten;
using Real = long double;
using Row = std::array<float, 3>;
using Values = std::vector<float>;
size_t checks = 0, numerical_failures = 0;
void require(bool ok, const std::string& message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
void near(Real got, Real want, const std::string& message, Real atol = 2e-7L, Real rtol = 3e-6L) {
    ++checks;
    if (std::isfinite(got) && std::isfinite(want) && std::abs(got - want) <= atol + rtol * std::abs(want)) return;
    if (++numerical_failures <= 16)
        std::cerr << "NUMERIC FAIL " << message << ": got=" << double(got) << " want=" << double(want) << '\n';
}
template<class F> void refused(F&& fn, const std::string& message) {
    bool failed = false;
    try { fn(); } catch (const std::exception&) { failed = true; }
    require(failed, message);
}
struct Fixture { std::vector<Row> raw; float weight = 1.f; };
size_t axis(const Row& row) { return size_t(std::min_element(row.begin(), row.end()) - row.begin()); }
std::vector<size_t> freeze_axes(const Fixture& f) {
    std::vector<size_t> axes;
    for (const auto& row : f.raw) axes.push_back(axis(row));
    return axes;
}
std::vector<Real> state(const Fixture& f) {
    std::vector<Real> values;
    for (const auto& row : f.raw) values.insert(values.end(), row.begin(), row.end());
    return values;
}
// Independent objective uses w/N, exp in long double and a standard stable
// minimum. A supplied branch freezes the nondifferentiable source argmin.
Real objective(const Fixture& f, const std::vector<Real>& values, const std::vector<size_t>* branch = nullptr) {
    if (f.weight <= 0) return 0;
    Real total = 0;
    for (size_t row = 0; row < f.raw.size(); ++row) {
        const Real minimum = branch ? values[3 * row + (*branch)[row]] :
            *std::min_element(values.begin() + 3 * row, values.begin() + 3 * row + 3);
        total += std::exp(minimum);
    }
    return Real(f.weight) / f.raw.size() * total;
}
std::vector<Real> reference(const Fixture& f) {
    std::vector<Real> result(3 * f.raw.size(), 0);
    if (f.weight > 0)
        for (size_t row = 0; row < f.raw.size(); ++row) {
            const size_t k = axis(f.raw[row]);
            result[3 * row + k] = Real(f.weight) / f.raw.size() * std::exp(Real(f.raw[row][k]));
        }
    return result;
}
Fixture fixture(size_t count) {
    Fixture f;
    f.weight = .125f;
    for (size_t i = 0; i < count; ++i) {
        Row row{-3.f + float(i % 11) / 16, -1.f + float(i % 7) / 8, .2f + float(i % 5) / 4};
        std::rotate(row.begin(), row.begin() + i % 3, row.end());
        f.raw.push_back(row);
    }
    return f;
}
const std::vector<std::pair<Row, size_t>>& selection_cases() {
    static const std::vector<std::pair<Row, size_t>> cases{
        {{1, 2, 3}, 0}, {{3, 1, 2}, 1}, {{2, 3, 1}, 2},
        {{1, 1, 2}, 0}, {{1, 2, 1}, 0}, {{2, 1, 1}, 1}, {{1, 1, 1}, 0},
        {{0.f, -0.f, 0.f}, 0}, {{-0.f, 0.f, -0.f}, 0},
        {{1, std::nextafter(1.f, 0.f), 1}, 1},
        {{1, 1, std::nextafter(1.f, 0.f)}, 2},
        {{std::nextafter(1.f, 2.f), 1, std::nextafter(1.f, 2.f)}, 1},
        {{-1, -1, std::nextafter(-1.f, -2.f)}, 2},
        {{22, 21, 23}, 1}, // renderer variance cap would pick X; flatten must pick Y
        {{1, 1000, 2000}, 0}, // unselected activation overflow must not be evaluated
        {{std::numeric_limits<float>::min(), 0, std::numeric_limits<float>::min()}, 1}
    };
    return cases;
}
void cpu_checks() {
    for (auto sh : {nf::Shape{0}, {1, 0}, {1, 2}, {1, 4}, {size_t(-1)}})
        refused([&] { nf::sizes(sh); }, "Shape refuses invalid/overflowing metadata");
    const size_t maximum = size_t(std::numeric_limits<int32_t>::max()) / 3;
    require(nf::sizes({maximum}).elements == 3 * maximum, "Signed CUDA n_elements boundary");
    refused([&] { nf::sizes({maximum + 1}); }, "3*N int overflow");
    for (size_t n : {1u, 2u, 255u, 256u, 257u, 262144u, 262145u, 5592407u}) {
        const auto z = nf::sizes({n});
        require(z.elements == 3 * n && z.workspace_bytes == 4 * (3 * n + 1) &&
                z.groups == std::min((n + 255) / 256, size_t{1024}), "Exact workspace/strided dispatch arithmetic");
    }
    const auto z = nf::sizes({257});
    nf::Options options;
    nf::validate_options(options, z);
    for (auto b : {nf::Boundary::MaskedGradient, nf::Boundary::AdamUpdate, nf::Boundary(99)}) {
        options.boundary = b;
        refused([&] { nf::validate_options(options, z); }, "Optimizer/masked-gradient boundary refuses");
    }
    options = {};
    for (float w : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min()}) {
        options.weight = w;
        refused([&] { nf::validate_options(options, z); }, "Nonfinite/positive-subnormal weight refusal");
    }
    options = {}; options.max_workspace_bytes = z.workspace_bytes - 1;
    refused([&] { nf::validate_options(options, z); }, "One-byte-short logical budget");
    options.max_workspace_bytes = z.workspace_bytes; nf::validate_options(options, z);
    for (float w : {0.f, -0.f, -1.f, -std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::max()}) {
        options.weight = w; options.max_workspace_bytes = 0; nf::validate_options(options, z);
        require(objective({{{1, 2, 3}}, w}, {1, 2, 3}) == 0, "Finite nonpositive source weight disables flatten");
    }
    require(nf::start_iteration(30000) == 6000 && nf::start_iteration(4) == 0 &&
            nf::start_iteration(5) == 1 && nf::start_iteration(0) == 0 && nf::start_iteration(-1) == 0,
            "Pinned schedule floor and max(1,total)");
    require(nf::start_iteration(std::numeric_limits<int32_t>::max()) == 429496736,
            "Schedule uses Float32 conversion/multiply, not total/5");
    for (bool enabled : {false, true}) for (bool fastgs : {false, true}) for (bool update : {false, true})
        for (int iteration : {5999, 6000, 6001})
            require(nf::effective_weight(.7f, {enabled, fastgs, update, iteration, 30000}) ==
                    (enabled && fastgs && update && iteration >= 6000 ? .7f : 0.f), "Inclusive schedule and all three caller gates");
    refused([&] { nf::effective_weight(1, {true, true, true, -1, 30000}); }, "Negative iteration refuses");
    refused([&] { nf::effective_weight(std::numeric_limits<float>::quiet_NaN(), {false, false, false, 0, 30000}); }, "Invalid config not concealed by disabled schedule");

    for (const auto& [row, expected] : selection_cases()) {
        require(axis(row) == expected, "Independent known raw-axis/tie case");
        Fixture f{{row}, .25f}; const auto gradient = reference(f);
        for (size_t k = 0; k < 3; ++k)
            near(gradient[k], k == expected ? .25L * std::exp(Real(row[expected])) : 0,
                 "Known branch derivative", 0, 1e-15L);
    }
    for (size_t n : {1u, 3u, 17u, 257u}) {
        auto f = fixture(n); auto values = state(f); const auto gradient = reference(f);
        const Real step = 1e-4L;
        for (size_t i = 0; i < values.size(); ++i) {
            const Real old = values[i]; values[i] = old + step; const Real plus = objective(f, values);
            values[i] = old - step; const Real minus = objective(f, values); values[i] = old;
            near((plus - minus) / (2 * step), gradient[i], "Independent smooth objective FD", 1e-11L, 2e-7L);
        }
        const Real loss = objective(f, values);
        near(std::accumulate(gradient.begin(), gradient.end(), Real(0)), loss, "Uniform log-scale shift derivative equals loss", 1e-15L, 1e-12L);
        for (auto& row : f.raw) for (auto& scale : row) scale += 1;
        near(objective(f, state(f)), std::exp(Real(1)) * loss, "Raw log-scale activation chain is exp, not 1 or 2*variance", 1e-10L, 2e-7L);
    }
    Fixture repeated{{{0, 1, 2}}, 1};
    const auto single = reference(repeated);
    repeated.raw.push_back(repeated.raw[0]);
    const auto twice = reference(repeated);
    near(single[0], 1, "One primitive normalization", 0, 0);
    near(twice[0], .5L, "Two primitive normalization, not channel mean", 0, 0);
    near(objective(repeated, state(repeated)), 1, "Duplicate population same mean objective", 0, 0);
    // At ties the chosen branch is a subgradient. Differentiating the true min
    // with a centered difference gives half the selected one-sided derivative.
    Fixture tied{{{0, 0, 0}}, 1}; auto values = state(tied); const auto branch = freeze_axes(tied);
    const Real h = 1e-5L;
    values[0] = h; const Real tp = objective(tied, values), fp = objective(tied, values, &branch);
    values[0] = -h; const Real tm = objective(tied, values), fm = objective(tied, values, &branch);
    near((fp - fm) / (2 * h), 1, "Detached selected-axis FD at tie", 1e-9L, 0);
    near((tp - tm) / (2 * h), .5L, "True-min centered FD is not source tie derivative", 3e-6L, 0);
    // A near tie remains a distinct raw branch, even if exp rounds to the same float.
    Fixture close{{{1, std::nextafter(1.f, 0.f), 1}}, .5f}; values = state(close);
    values[1] += 1e-9L; const Real cp = objective(close, values); values[1] -= 2e-9L;
    near((cp - objective(close, values)) / 2e-9L, reference(close)[1], "Near-tie FD without crossing the branch", 2e-7L, 1e-6L);
    const float x = 22, y = 21, zz = 23;
    require(std::min(x, 20.f) == std::min(y, 20.f) && std::min(y, 20.f) == std::min(zz, 20.f), "Renderer variance-cap tie fixture");
    require(axis({x, y, zz}) == 1, "Flatten raw minimum differs from renderer capped-variance minimum");

    // Optimizer boundary proof: multiplying a gradient by a freeze/crop LR
    // factor changes moments. The pin multiplies the step size only. This is
    // illustrative unquantized scalar math, NOT a joint-codec Adam oracle.
    const Real old_m = .2L, old_v = .3L, g = 1, lr_factor = .25L;
    const Real m = .9L * old_m + .1L * g, v = .999L * old_v + .001L * g * g;
    const Real wrong_m = .9L * old_m + .1L * lr_factor * g;
    const Real wrong_v = .999L * old_v + .001L * lr_factor * lr_factor * g * g;
    require(m != wrong_m && v != wrong_v, "Freeze/crop LR scaling must not be applied to raw gradient");
    require(.9L * old_m != old_m && .999L * old_v != old_v, "Zeroing gradient still decays moments; source zero LR mask skips moment update");
    // Explicit expression rounding matters for large live populations.
    const uint32_t elements = 3u * 5592407u;
    require(float(elements) == 16777220.f && uint32_t(float(elements)) != elements, "Float32 n_elements cast is visible above 2^24");
    std::cout << (numerical_failures ? "FAIL" : "PASS") << " Flatten independent CPU objective/FD/metadata: " << checks << " checks; numerical failures=" << numerical_failures << "; no GPU initialized\n";
}

#ifndef NORMAL_FLATTEN_CPU_ONLY
bool same_bits(const Values& a, const Values& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
Values flatten(const Fixture& f) {
    Values values;
    for (const auto& row : f.raw) values.insert(values.end(), row.begin(), row.end());
    return values;
}
struct Rig {
    Session& s; nf::Foundation& module;
    Buffer<float>& raw = s.buffers["flatten_raw"];
    Buffer<float>& gradient = s.buffers["flatten_gradient"];
    Values input, seed;
    void upload(const Fixture& f, bool zero = false) {
        input = flatten(f); seed.resize(input.size());
        for (size_t i = 0; i < seed.size(); ++i) seed[i] = zero ? 0.f : (i % 4 == 0 ? -0.f : (i % 2 ? -.02f : .03f));
        s.upload(raw, input); s.upload(gradient, seed);
    }
    nf::Input in() const { return {raw, {input.size() / 3}}; }
    void run(float weight) { module.add(in(), {weight}, gradient); }
    void unchanged() {
        require(same_bits(s.read(raw), input), "Raw source bytes unchanged");
        require(same_bits(s.read(gradient), seed), "Refusal/no-op preserved every seed bit");
    }
};
void compare(Rig& r, const Fixture& f, bool zero = false) {
    r.upload(f, zero); const auto expected = reference(f);
    const size_t before = r.s.pipeline.getCurrentAllocSize();
    r.run(f.weight); auto got = r.s.read(r.gradient);
    require(r.s.pipeline.getCurrentAllocSize() == before, "Success releases private buffers");
    for (size_t i = 0; i < got.size(); ++i) {
        if (expected[i] == 0) require(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(r.seed[i]), "Unselected or disabled seed bits preserved");
        else near(got[i], Real(r.seed[i]) + expected[i], "GPU vs independent derivative at cell " + std::to_string(i), zero ? 0.L : 2e-7L);
    }
    require(same_bits(r.s.read(r.raw), r.input), "Success leaves raw source bytes unchanged");
    r.run(f.weight); got = r.s.read(r.gradient);
    for (size_t i = 0; i < got.size(); ++i)
        near(got[i], Real(r.seed[i]) + 2 * expected[i], "Repeated ADDITIVE derivative", zero ? 0.L : 3e-7L, 4e-6L);
}
void gpu_cases(Rig& r) {
    for (size_t n : {1u, 2u, 3u, 255u, 256u, 257u, 1025u, 262145u}) compare(r, fixture(n));
    // Relative-only checks on zero seeds make tiny 1/N contributions observable.
    for (size_t n : {1u, 257u, 262145u}) compare(r, fixture(n), true);
    for (const auto& [row, expected_axis] : selection_cases()) {
        Fixture f{{row}, .25f}; compare(r, f, true);
        const auto got = r.s.read(r.gradient);
        for (size_t k = 0; k < 3; ++k) require(k == expected_axis ? got[k] > 0 : got[k] == 0, "GPU exact tie/near-tie/cap raw-axis selection");
    }
    auto f = fixture(17);
    for (float w : {0.f, -0.f, -1.f, .25f, 2.f}) { f.weight = w; compare(r, f); }
    f = {{{0, 1, 2}}, 1}; r.upload(f); r.seed = {-1.f, -0.f, std::numeric_limits<float>::denorm_min()};
    r.s.upload(r.gradient, r.seed); r.run(1);
    auto got = r.s.read(r.gradient);
    require(std::bit_cast<uint32_t>(got[0]) == 0 && std::bit_cast<uint32_t>(got[1]) == 0x80000000u &&
            std::bit_cast<uint32_t>(got[2]) == 1, "Exact cancellation and unselected zero/subnormal seed bits");
    f = {{{0, 1, 2}}, 1}; r.upload(f); r.seed = {10000, 10000, -10000}; r.s.upload(r.gradient, r.seed); r.run(1);
    require(r.s.read(r.gradient) == Values({10001, 10000, -10000}), "Addition occurs AFTER the raster +/-1e4 clamp");
    // GPU derivative vs an independent objective FD, not a fabricated GPU loss.
    f = fixture(5); r.upload(f, true); r.run(f.weight); got = r.s.read(r.gradient); auto values = state(f);
    for (size_t i = 0; i < values.size(); ++i) {
        const Real old = values[i]; values[i] += 1e-4L; const Real plus = objective(f, values);
        values[i] = old - 1e-4L; const Real minus = objective(f, values); values[i] = old;
        near(got[i], (plus - minus) / 2e-4L, "GPU derivative vs CPU objective FD", 1e-8L, 4e-6L);
    }
    // Disabled source helper returns before raw loads and never modifies grads.
    f = fixture(2); r.upload(f);
    r.input = {std::bit_cast<float>(0x7fc00123u), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), 0, 1, 2};
    r.seed = {std::bit_cast<float>(0x7fc00456u), -0.f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::infinity(), 4, 5};
    r.s.upload(r.raw, r.input); r.s.upload(r.gradient, r.seed);
    const auto before = r.s.pipeline.getCurrentAllocSize(); r.s.pipeline.setAllocationLimit(before);
    for (float w : {0.f, -0.f, -1.f, -std::numeric_limits<float>::denorm_min()}) {
        r.module.add(r.in(), {w, nf::Boundary::PreFusedAdam, 0}, r.gradient); r.unchanged();
        require(r.s.pipeline.getCurrentAllocSize() == before, "Disabled call allocates nothing");
    }
    r.s.pipeline.setAllocationLimit(448u * 1024 * 1024);
}
struct Restore {
    Buffer<float>& b; decltype(Buffer<float>{}.deviceBuffer) saved;
    explicit Restore(Buffer<float>& value) : b(value), saved(value.deviceBuffer) {}
    ~Restore() { b.deviceBuffer = saved; }
};
void gpu_refusals(Rig& r) {
    const auto f = fixture(257); r.upload(f);
    auto run = [&] { r.run(f.weight); };
    for (auto layout : {nf::Layout::ChannelMajor, nf::Layout::Strided, nf::Layout(99)}) {
        auto in = r.in(); in.layout = layout;
        refused([&] { r.module.add(in, {}, r.gradient); }, "Unsupported layout"); r.unchanged();
    }
    for (auto space : {nf::ScaleSpace::ActivatedScale, nf::ScaleSpace::Variance, nf::ScaleSpace(99)}) {
        auto in = r.in(); in.space = space;
        refused([&] { r.module.add(in, {}, r.gradient); }, "Raw log-scale only"); r.unchanged();
    }
    for (auto boundary : {nf::Boundary::MaskedGradient, nf::Boundary::AdamUpdate, nf::Boundary(99)}) {
        refused([&] { r.module.add(r.in(), {1, boundary}, r.gradient); }, "No fake optimizer/mask semantics"); r.unchanged();
    }
    for (auto shape : {nf::Shape{0}, {1}, {257, 4}, {size_t(-1)}, {size_t(std::numeric_limits<int32_t>::max()) / 3 + 1}}) {
        auto in = r.in(); in.shape = shape;
        refused([&] { r.module.add(in, {}, r.gradient); }, "Shape/overflow/exact extent"); r.unchanged();
    }
    for (auto* b : {&r.raw, &r.gradient}) for (unsigned fault = 0; fault < 8; ++fault) {
        { Restore saved(*b); auto& v = b->deviceBuffer;
            if (fault == 0) --v.size;
            if (fault == 1) v.size += 4;
            if (fault == 2) v.capacity = 1;
            if (fault == 3) v.offset = 1;
            if (fault == 4) v.allocSize = 1;
            if (fault == 5) v.buffer = VK_NULL_HANDLE;
            if (fault == 6) v.offset = std::numeric_limits<VkDeviceSize>::max();
            if (fault == 7) v.offset = v.allocSize;
            refused(run, "Invalid descriptor/backing range"); }
        r.unchanged();
    }
    for (float weight : {0.f, 1.f}) {
        refused([&] { r.module.add(r.in(), {weight}, r.raw); }, "Exact object alias even disabled"); r.unchanged();
        { Restore saved(r.gradient); r.gradient.deviceBuffer = r.raw.deviceBuffer;
            refused([&] { r.run(weight); }, "Shallow alias even disabled"); }
        r.unchanged();
    }
    { DeviceGuard batch(&r.s.pipeline); refused(run, "Active command batch refusal"); } r.unchanged();
    for (float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min()}) {
        refused([&] { r.run(bad); }, "Invalid weight"); r.unchanged();
    }
    refused([&] { r.module.add(r.in(), {1, nf::Boundary::PreFusedAdam, nf::sizes({257}).workspace_bytes - 1}, r.gradient); }, "Logical budget"); r.unchanged();
    auto& allocation_probe = r.s.buffers["flatten_allocation_probe"];
    const auto before_probe = r.s.pipeline.getCurrentAllocSize();
    r.s.pipeline.resizeDeviceBuffer(allocation_probe, nf::sizes({257}).elements, false);
    const auto first_allocation_bytes = r.s.pipeline.getCurrentAllocSize() - before_probe;
    r.s.pipeline.destroyBuffer(allocation_probe.deviceBuffer);
    require(first_allocation_bytes > 0 && r.s.pipeline.getCurrentAllocSize() == before_probe,
            "Measure actual first private allocation size for partial-allocation refusal");
    for (bool partial : {false, true}) {
        const auto before = r.s.pipeline.getCurrentAllocSize();
        r.s.pipeline.setAllocationLimit(before + (partial ? first_allocation_bytes : 0));
        refused(run, "Physical allocation budget, including partial allocation cleanup");
        r.s.pipeline.setAllocationLimit(448u * 1024 * 1024); r.unchanged();
        require(r.s.pipeline.getCurrentAllocSize() == before, "Failed allocation releases owned temporaries");
    }
    // Last row is corrupt, to detect accidental partial output commit.
    for (bool seed : {false, true}) for (unsigned channel = 0; channel < 3; ++channel)
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            r.upload(f); (seed ? r.seed : r.input)[r.input.size() - 3 + channel] = bad;
            r.s.upload(seed ? r.gradient : r.raw, seed ? r.seed : r.input);
            const auto before = r.s.pipeline.getCurrentAllocSize();
            refused(run, "Late nonfinite source/seed refuses all rows"); r.unchanged();
            require(r.s.pipeline.getCurrentAllocSize() == before, "Data refusal releases temporaries");
        }
    for (unsigned channel = 0; channel < 3; ++channel) for (float bad : {std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min()}) {
        r.upload(f); r.input[r.input.size() - 3 + channel] = bad; r.s.upload(r.raw, r.input);
        refused(run, "Subnormal-sensitive raw-axis selection is unsupported"); r.unchanged();
    }
    r.upload(f); r.seed[axis(f.raw[0])] = std::numeric_limits<float>::denorm_min(); r.s.upload(r.gradient, r.seed);
    refused(run, "Selected subnormal seed refuses"); r.unchanged();
    for (auto [row, weight] : std::vector<std::pair<Row, float>>{
            {{100, 101, 102}, 1}, {{-100, -99, -98}, 1}, {{-1000, -999, -998}, 1},
            {{-80, -79, -78}, std::numeric_limits<float>::max()}, {{88, 89, 90}, 1}}) {
        Fixture bad{{row}, weight}; r.upload(bad);
        refused([&] { r.run(weight); }, "Exp/product/factor overflow or underflow refuses"); r.unchanged();
    }
    Fixture tiny{std::vector<Row>(1024, Row{-86, -85, -84}), 1}; r.upload(tiny);
    refused([&] { r.run(1); }, "Divided delta underflow is unsupported"); r.unchanged();
    Fixture sum_overflow{{{0, 1, 2}}, 1e38f}; r.upload(sum_overflow);
    r.seed[0] = std::numeric_limits<float>::max(); r.s.upload(r.gradient, r.seed);
    refused([&] { r.run(sum_overflow.weight); }, "Finite seed plus finite delta overflow"); r.unchanged();
    // Legitimate normal operands with subnormal cancellation. Either preserved
    // subnormal or backend FTZ must refuse, without widening the supported set.
    Fixture cancellation{{{0, 1, 2}}, std::numeric_limits<float>::min()}; r.upload(cancellation);
    r.seed[0] = -std::nextafter(std::numeric_limits<float>::min(), 1.f); r.s.upload(r.gradient, r.seed);
    refused([&] { r.run(cancellation.weight); }, "Subnormal cancellation result refuses"); r.unchanged();
    compare(r, f); // Recovery after every refusal category.
}
void gpu_views(Rig& r) {
    const auto f = fixture(17); r.upload(f); const size_t cells = r.input.size();
    VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(r.s.context.physical, &props);
    const size_t align = std::max<size_t>(4, props.limits.minStorageBufferOffsetAlignment) / 4;
    const size_t prefix = ((cells + align - 1) / align) * align;
    auto& raw_owner = r.s.buffers["flatten_raw_view_owner"];
    auto& grad_owner = r.s.buffers["flatten_grad_view_owner"];
    Values ri(prefix + cells + 7, 79), gi(prefix + cells + 7, 83);
    std::copy(r.input.begin(), r.input.end(), ri.begin() + prefix);
    std::copy(r.seed.begin(), r.seed.end(), gi.begin() + prefix);
    r.s.upload(raw_owner, ri); r.s.upload(grad_owner, gi);
    Buffer<float> rv, gv;
    rv.deviceBuffer = raw_owner.deviceBuffer; gv.deviceBuffer = grad_owner.deviceBuffer;
    for (auto* b : {&rv, &gv}) { b->deviceBuffer.offset = prefix * 4; b->deviceBuffer.size = b->deviceBuffer.capacity = cells * 4; }
    r.module.add({rv, {17}}, {f.weight}, gv);
    const auto got = r.s.read(grad_owner); const auto expected = reference(f);
    for (size_t i = 0; i < got.size(); ++i)
        if (i >= prefix && i < prefix + cells) near(got[i], Real(gi[i]) + expected[i - prefix], "Aligned nonzero-offset output view");
        else require(got[i] == gi[i], "Output view canaries unchanged");
    require(same_bits(r.s.read(raw_owner), ri), "Input view and surrounding bytes unchanged");
    Buffer<float> same_owner; same_owner.deviceBuffer = grad_owner.deviceBuffer;
    same_owner.deviceBuffer.size = same_owner.deviceBuffer.capacity = cells * 4;
    refused([&] { r.module.add({same_owner, {17}}, {f.weight}, gv); }, "Disjoint same-VkBuffer source/output views unsupported");
    require(same_bits(r.s.read(grad_owner), got), "Alias refusal leaves owner unchanged");
}
#endif
} // namespace
int main(int argc, char** argv) {
    try {
        bool cpu = false; std::filesystem::path shaders;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--cpu-only") cpu = true;
            else if (arg == "--shader-dir" && i + 1 < argc) shaders = argv[++i];
            else throw std::invalid_argument("Usage: --cpu-only OR --shader-dir <isolated SPIR-V directory>");
        }
        cpu_checks();
        require(numerical_failures == 0, "CPU reference checks failed");
#ifndef NORMAL_FLATTEN_CPU_ONLY
        if (cpu) return 0;
        if (shaders.empty()) throw std::invalid_argument("GPU mode requires explicit --shader-dir");
        Session session(lfs::mac_preview::find_shaders({}), 512u * 1024 * 1024);
        nf::Foundation module(session, shaders); Rig r{session, module};
        gpu_cases(r); gpu_refusals(r); gpu_views(r);
        require(numerical_failures == 0, "GPU numerical mismatches (other refusal/view tests still ran)");
        std::cout << "PASS Flatten GPU mode: " << checks << " total checks on " << session.device_name() << '\n';
        std::cout << "CUDA producer arithmetic, renderer and joint Adam integration remain unverified.\n";
#else
        (void)cpu; (void)shaders;
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL Flatten: " << e.what() << '\n'; return 1;
    }
}
