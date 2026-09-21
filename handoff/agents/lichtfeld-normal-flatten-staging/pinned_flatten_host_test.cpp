/* SPDX-License-Identifier: GPL-3.0-or-later */
// Executes the BYTE-EXACT pinned helper body on the HOST with __device__ erased.
// This proves source branch/field semantics only, not CUDA expf/FTZ/FMA behavior.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include "source-evidence/src__training__rasterization__fastgs__rasterization__include__fused_adam_types.h"
#include "pinned_flatten_excerpt.hpp" // generated from the verified pinned blob, no hand-written replica

namespace {
using namespace fast_lfs::rasterization;
using Row = std::array<float, 3>;
size_t checks = 0;
void check(bool ok, const char* why) { ++checks; if (!ok) throw std::runtime_error(why); }
void close(long double a, long double b) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= 2e-8L + 4e-6L * std::abs(b), "Source helper vs independent exp/min objective");
}
void run(FusedAdamSettings settings, FusedAdamParam param, const Row& raw, const Row& seed, Row& out) {
    Row copy = raw;
    param.param = copy.data();
    float gradients[3] = {seed[0], seed[1], seed[2]};
    add_flatten_regularization_grads(settings, param, 0, gradients);
    std::copy_n(gradients, 3, out.begin());
    check(copy == raw, "Actual source helper leaves raw values unchanged");
}
} // namespace
int main() {
    try {
        FusedAdamSettings s; s.flatten_reg_weight = .5f;
        FusedAdamParam p; p.n_elements = 3; p.n_attributes = 3;
        const Row seed{-0.f, .25f, -.5f}; Row out;
        const bool mask[] = {true};
        // Actual source helper ignores these fields; the later Adam step owns them.
        p.enabled = false; p.frozen_mask = mask; p.frozen_mask_size = 1; p.frozen_lr_scale = 0;
        p.crop_damping_mask = mask; p.crop_damping_mask_size = 1; p.cropbox_lr_scale = 0;
        for (const auto& [raw, axis] : std::vector<std::pair<Row, size_t>>{
                {{0, 1, 2}, 0}, {{1, 0, 2}, 1}, {{1, 2, 0}, 2},
                {{0, 0, 1}, 0}, {{0, 1, 0}, 0}, {{1, 0, 0}, 1}, {{0, 0, 0}, 0},
                {{-0.f, 0.f, -0.f}, 0}, {{22, 21, 23}, 1},
                {{1, std::nextafter(1.f, 0.f), 1}, 1}, {{1, 1, std::nextafter(1.f, 0.f)}, 2}}) {
            run(s, p, raw, seed, out);
            for (size_t k = 0; k < 3; ++k) {
                if (k == axis) close(out[k], seed[k] + .5L * std::exp(static_cast<long double>(raw[k])));
                else check(std::bit_cast<uint32_t>(out[k]) == std::bit_cast<uint32_t>(seed[k]), "Actual source tie/nonselected seed bytes");
            }
        }
        // Independent finite differences against actual source derivative in all
        // channels. No source branch/formula is reused by the objective.
        for (int i = 0; i < 128; ++i) {
            Row raw{-2.f + float(i % 9) / 16, -.2f + float(i % 7) / 8, .4f + float(i % 11) / 4};
            std::rotate(raw.begin(), raw.begin() + i % 3, raw.end());
            const unsigned n = 1 + unsigned(i); p.n_elements = int(3 * n);
            run(s, p, raw, {0, 0, 0}, out);
            std::array<long double, 3> values{raw[0], raw[1], raw[2]};
            auto objective = [&] { return .5L / n * std::exp(*std::min_element(values.begin(), values.end())); };
            for (size_t k = 0; k < 3; ++k) {
                const auto old = values[k]; values[k] += 1e-4L; const auto plus = objective();
                values[k] = old - 1e-4L; const auto minus = objective(); values[k] = old;
                close(out[k], (plus - minus) / 2e-4L);
            }
        }
        // Source guard returns before any raw load. Null pointer here is deliberate.
        p.param = nullptr; p.n_elements = 3;
        const float qnan = std::bit_cast<float>(0x7fc00456u);
        for (float weight : {0.f, -0.f, -1.f}) {
            s.flatten_reg_weight = weight; float g[3] = {qnan, -0.f, std::numeric_limits<float>::infinity()};
            add_flatten_regularization_grads(s, p, 0, g);
            check(std::bit_cast<uint32_t>(g[0]) == 0x7fc00456u && std::bit_cast<uint32_t>(g[1]) == 0x80000000u &&
                  g[2] == std::numeric_limits<float>::infinity(), "Actual source nonpositive weight does not load or change bytes");
        }
        s.flatten_reg_weight = 1;
        for (int count : {0, -1}) {
            p.n_elements = count; float g[3] = {1, 2, 3}; add_flatten_regularization_grads(s, p, 0, g);
            check(g[0] == 1 && g[1] == 2 && g[2] == 3, "Actual helper nonpositive element guard; public standalone empty call deliberately refuses");
        }
        p.n_elements = 16777221; run(s, p, {0, 1, 2}, {0, 0, 0}, out);
        check(std::bit_cast<uint32_t>(out[0]) == std::bit_cast<uint32_t>(3.f / 16777220.f), "Actual source Float32 count conversion, not simplified weight/N");
        p.n_elements = 3; s.flatten_reg_weight = std::numeric_limits<float>::max();
        run(s, p, {-80, -79, -78}, {0, 0, 0}, out);
        check(std::isinf(out[0]), "Actual host source factor overflow despite finite mathematical w*exp(-80); adapter refuses");
        s.flatten_reg_weight = 1;
        // Nonfinite input is not a CUDA sample-validity gate. The strict adapter
        // refuses these rather than claiming a source skip or replacing NaNs.
        Row nan_raw{qnan, -2, 0}; p.param = nan_raw.data(); float g[3] = {0, 0, 0};
        add_flatten_regularization_grads(s, p, 0, g);
        check(g[0] == 0 && g[1] > 0 && g[2] == 0, "Actual unchecked first-channel NaN selects Y");
        nan_raw = {0, -2, qnan}; g[0] = g[1] = g[2] = 0;
        add_flatten_regularization_grads(s, p, 0, g);
        check(std::isnan(g[2]), "Actual unchecked last-channel NaN poisons selected gradient");
        std::cout << "PASS exact pinned helper HOST execution: " << checks << " checks; no CUDA/GPU execution\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL pinned host helper: " << e.what() << '\n'; return 1; }
}
