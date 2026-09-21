// Compile/link compatibility probe of the entire original translation unit.
// No replacement diagnostics or stream-context definitions are supplied.
#include "/Users/ben/dev/arachnid-lichtfeld/src/training/kernels/pruning_kernels.cu"
int main() {
    // Exercise the public launcher entry point in the host link check.
    lfs::training::pruning::launch_compute_dead_mask(nullptr, nullptr, nullptr, 0, 0.05f, nullptr);
    return 0;
}
