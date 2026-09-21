/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "training/vulkan/masked_cli.hpp"
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif
#include <bit>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace mc = lfs::training::vulkan::masked_cli;
using Json = nlohmann::json;
namespace fs = std::filesystem;
namespace {
size_t checks = 0;
void check(bool b, std::string_view message) {
    ++checks;
    if (!b) throw std::runtime_error(std::string(message));
}
template<class F> void refuse(F fn, std::string_view fragment) {
    bool threw = false;
    try { fn(); } catch (const std::exception& e) {
        threw = true;
        check(std::string_view(e.what()).find(fragment) != std::string_view::npos,
              std::string("specific refusal: ") + e.what() + " wanted " + std::string(fragment));
    }
    check(threw, "expected refusal");
}
std::vector<std::byte> read(const fs::path& p, uint64_t limit = 1<<20) {
    // Test fixture IO, not the production descriptor-stable proof implementation.
    const auto n = fs::file_size(p);
    if (n > limit) throw std::runtime_error("fixture read bound");
    std::vector<std::byte> bytes(n);
    std::ifstream in(p, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(n))) throw std::runtime_error("fixture read");
    return bytes;
}
void write(const fs::path& p, const std::vector<std::byte>& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    if (!out) throw std::runtime_error("fixture write");
}
std::string hash(std::span<const std::byte> data) {
    unsigned char digest[32];
#if defined(__APPLE__)
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
#else
    SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), digest);
#endif
    std::string result;
    for (auto c : digest) { result += "0123456789abcdef"[c>>4]; result += "0123456789abcdef"[c&15]; }
    return result;
}
Json json_file(const fs::path& path) {
    const auto bytes = read(path);
    return Json::parse(reinterpret_cast<const char*>(bytes.data()), reinterpret_cast<const char*>(bytes.data()) + bytes.size());
}
struct Rig {
    fs::path dir;
    Json manifest;
    std::optional<mc::Config> config = mc::parse({{"--mask-mode", "segment"}});
    size_t reads = 0;
    Rig(const fs::path& source, const fs::path& temporary) : dir(fs::canonical(temporary)) {
        for (const auto& entry : fs::directory_iterator(source))
            if (entry.is_regular_file()) fs::copy_file(entry.path(), dir/entry.path().filename());
        manifest = json_file(dir/"dataset.json");
    }
    auto load(mc::Limits limits = {}) {
        return mc::load(manifest, dir/"dataset.json", config,
            [&](const auto& p, uint64_t n) { ++reads; return read(p,n); }, hash, limits);
    }
    Json& frame() { return manifest["frames"][0]; }
    Json& mask() { return frame()["prepared_mask"]; }
    void type(std::string_view filename, std::string_view dtype) {
        const auto bytes = read(dir/filename);
        mask()["file"] = filename;
        mask()["bytes"] = uint64_t(bytes.size());
        mask()["sha256"] = hash(bytes);
        mask()["dtype"] = dtype;
    }
};
void arguments() {
    check(!mc::parse({}), "legacy has no config");
    check(!mc::parse({{"--loss","l2"},{"--strategy","gradient-refine"}}), "legacy unrelated options untouched");
    for (auto mode : {"none","segment","ignore","segment-and-ignore","alpha-consistent"}) {
        const auto c = mc::parse({{"--mask-mode",mode}});
        check(c.has_value(), "all declared modes parsed");
        check(c->background == std::array<float,3>{0,0,0}, "explicit black default");
    }
    auto c = mc::parse({{"--mask-mode","segment"},{"--mask-opacity-power","-3.5"},
        {"--mask-opacity-scale","0"},{"--mask-background","-0,0.125,1"}});
    check(c->opacity_power == -3.5f && c->opacity_scale == 0 && std::signbit(c->background[0]), "finite source ranges and zero/sign retained");
    c = mc::parse({{"--mask-mode","alpha-consistent"},{"--mask-alpha-weight","-2.5"}});
    check(c->alpha_weight == -2.5f, "source alpha weight not clamped");
    for (auto v : {"", "SEGMENT", "decoupled", "segment "})
        refuse([&]{mc::parse({{"--mask-mode",v}});}, "unsupported mask mode");
    for (auto key : {"--mask-opacity-power","--mask-opacity-scale","--mask-alpha-weight","--mask-background"})
        refuse([&]{mc::parse({{key,"1"}});}, "explicit --mask-mode");
    refuse([]{mc::parse({{"--mask-mode","segment"},{"--mask-threshold","0.5"}});}, "unknown mask option");
    refuse([]{mc::parse({{"--mask-mode","none"},{"--mask-opacity-scale","1"}});}, "opacity options");
    refuse([]{mc::parse({{"--mask-mode","ignore"},{"--mask-alpha-weight","1"}});}, "alpha weight");
    for (auto v : {"nan","inf","-inf","1e99","1x"," 1","1 ","+1","0x1p0","","1e-99"})
        refuse([&]{mc::parse({{"--mask-mode","segment"},{"--mask-opacity-power",v}});}, "finite decimal");
    refuse([]{mc::parse({{"--mask-mode","segment"},{"--mask-opacity-scale","-1"}});}, "nonnegative");
    for (auto v : {"1", "1,2", "1,2,3,4", "1,,3", "1,2,inf", "1,2,3 "})
        refuse([&]{mc::parse({{"--mask-mode","segment"},{"--mask-background",v}});}, "Masked CLI:");
    check(mc::is_option("--mask-mode") && !mc::is_option("--mask-invert"), "CLI allowlist exact");
}
void admission_and_recipe() {
    auto c = mc::parse({{"--mask-mode","ignore"}});
    for (auto [loss,ssim] : {std::pair{"l1",0.f}, {"l1-ssim",0.f}, {"l1-ssim",.2f}, {"l1-ssim",1.f}}) {
        mc::admit(c,loss,ssim,"fixed-count",0,0,0,false,false); check(true, "supported routes");
    }
    refuse([&]{mc::admit(c,"l2",0,"fixed-count",0,0,0,false,false);}, "coupled L1/SSIM");
    for (float x : {-1.f,1.01f,std::numeric_limits<float>::quiet_NaN()})
        refuse([&]{mc::admit(c,"l1-ssim",x,"fixed-count",0,0,0,false,false);}, "SSIM");
    refuse([&]{mc::admit(c,"l1",.2f,"fixed-count",0,0,0,false,false);}, "SSIM");
    for (unsigned i=0;i<4;++i)
        refuse([&]{mc::admit(c,"l1",0,i==0?"gradient-refine":"fixed-count",i==1?.1f:0,i==2?.1f:0,i==3?.1f:0,false,false);}, "first masked slice");
    refuse([&]{mc::admit(c,"l1",0,"fixed-count",0,0,0,true,false);}, "resume/inspection unsupported");
    refuse([&]{mc::admit(c,"l1",0,"fixed-count",0,0,0,false,true);}, "resume/inspection unsupported");
    mc::admit({},"l2",0,"gradient-refine",.2f,.3f,.4f,true,true);
    const auto old = Json::parse(R"({"version":2,"backend":"apple-vulkan-experimental","build_identity":"test-build","sampling":"mt19937_64-modulo-training-count","rates":[0.00016,0.0025,0.000125,0.005,0.001,0.05],"adam_beta1":0.9,"adam_beta2":0.999,"adam_epsilon":1e-15,"loss":"l1-ssim","ssim_weight":0.2,"depth_weight":0.0,"regularization":{"scaleWeight":0.0,"opacityWeight":0.0,"parameterization":"activated-mean-raw-gradient"},"rasterizer":"vulkan-pinhole","optimizer":"dense-fp32","precision":"fp32-precise","strategy":"fixed-count","refinement":null})");
    check(mc::recipe(old,{}).dump() == old.dump(), "unmasked serialized bytes identical");
    const auto added = mc::recipe(old,c);
    auto restored = added; restored.erase("masked_loss"); restored["version"] = 2;
    check(restored.dump()==old.dump(), "all original recipe options preserved");
    check(added.at("version")==3 && added.at("masked_loss").at("mode")=="ignore" &&
          added.at("masked_loss").at("continuation_supported")==false, "versioned scoped recipe");
    for (auto key : {"mode","background","opacity_power","opacity_scale","alpha_weight","target_layout","target_dtype","route","preparation","roi"})
        check(added.at("masked_loss").contains(key), "complete recipe options");
    auto changed = *c; changed.background[0]=.125f;
    check(mc::recipe(old,changed).dump()!=added.dump(), "background changes recipe identity");
    changed=*c; changed.opacity_power=3;
    check(mc::recipe(old,changed).dump()!=added.dump(), "auxiliary settings change recipe identity");
    changed=*c; changed.mode=mc::Mode(99);
    refuse([&]{mc::recipe(old,changed);}, "unknown mode");
    refuse([&]{mc::recipe(added,c);}, "original recipe v2");
}
void payloads(Rig& r) {
    const auto original = r.manifest;
    const auto bytes = read(r.dir/"mask.f32");
    const auto hashes = json_file(r.dir/"SHA256.json");
    for (const auto& [filename, digest] : hashes.items())
        check(hash(read(r.dir/filename))==digest.get<std::string>(), "independently authored SHA");
    auto result = r.load();
    check(result.size()==1 && result[0].width==3 && result[0].height==2, "camera plane association");
    const std::array<uint32_t,6> expected{0x80000000,1,0x3e800000,0x3f800000,0x43000000,0x437b0000};
    for (size_t i=0;i<expected.size();++i)
        check(std::bit_cast<uint32_t>(result[0].mask->words[i])==expected[i], "exact f32 bits, including subnormal and -0");
    check(result[0].roi->words==std::vector<float>({1,0,.5f,1,.25f,0}), "ROI unchanged");
    for (auto mode : {"segment","ignore","segment-and-ignore","alpha-consistent"}) {
        r.config=mc::parse({{"--mask-mode",mode}});
        for (auto [file,dtype] : {std::pair{"mask.f32","float32-le"}, {"mask.u8","uint8"}, {"mask.bool","bool8"}}) {
            r.type(file,dtype); result=r.load();
            const auto raw=read(r.dir/file);
            check(result[0].mask->dtype == (dtype==std::string_view("float32-le") ? mc::DType::Float32 : dtype==std::string_view("uint8") ? mc::DType::UInt8 : mc::DType::Bool), "dtype retained for GPU declaration");
            check(std::memcmp(result[0].mask->words.data(),raw.data(),raw.size())==0, "all mode/dtype payload bytes preserved");
            if (dtype==std::string_view("uint8")) {
                check(std::bit_cast<uint32_t>(result[0].mask->words[0])==0xfa807f00u, "packed UInt8 order");
                check(std::bit_cast<uint32_t>(result[0].mask->words[1])==0x0000fffbu, "zero tail, no normalization/band remap");
            }
        }
    }
    r.manifest=original; r.config=mc::parse({{"--mask-mode","none"}}); r.frame().erase("prepared_mask");
    result=r.load(); check(!result[0].mask && result[0].roi.has_value(), "None uses real ROI only");
    r.manifest=original; r.config=mc::parse({{"--mask-mode","segment"}}); r.frame().erase("roi");
    result=r.load(); check(result[0].mask && !result[0].roi, "segment no ROI is a real route");
    r.manifest=original; r.config.reset();
    refuse([&]{r.load();}, "explicit --mask-mode");
    r.manifest.erase("masked_loss"); r.manifest["schema_version"]=1u; r.manifest["kind"]="lichtfeld-apple-experimental-rgb";
    refuse([&]{r.load();}, "explicit --mask-mode");
    r.frame().erase("prepared_mask"); r.frame().erase("roi"); r.reads=0;
    check(r.load().empty() && r.reads==0, "legacy path performs no new reads");
    r.manifest=original; r.config=mc::parse({{"--mask-mode","segment"}});
    check(read(r.dir/"mask.f32")==bytes, "successful loading never writes sources");
}
void metadata_refusals(Rig& r) {
    const auto original = r.manifest;
    auto bad = [&](auto mutate, std::string_view message) {
        r.manifest=original; mutate(); r.reads=0;
        refuse([&]{r.load();}, message);
        check(r.reads==0, "metadata refusal precedes every payload read");
    };
    bad([&]{r.manifest["schema_version"]=1u;}, "dataset v2");
    bad([&]{r.manifest["schema_version"]=2.0;}, "unsigned integer");
    bad([&]{r.manifest["unknown_mode"]=true;}, "unknown masked metadata");
    bad([&]{r.frame()["mask"]=true;}, "unknown masked metadata");
    bad([&]{r.frame().erase("rgb");}, "incomplete RGB");
    bad([&]{r.frame().erase("rgb8_sha256");}, "incomplete RGB");
    bad([&]{r.frame()["camera"]["distortion"]=Json::array();}, "metadata fields");
    bad([&]{r.manifest["kind"]="lichtfeld-apple-experimental-rgb";}, "dataset v2");
    bad([&]{r.manifest["masked_loss"]["rgb_layout"]="CHW";}, "unsupported mask preparation");
    bad([&]{r.manifest["masked_loss"]["threshold"]=.5;}, "metadata fields");
    bad([&]{r.manifest["masked_loss"]["preparation"]="raw";}, "unsupported mask preparation");
    bad([&]{r.manifest["depth"]=Json::object();}, "depth dataset");
    bad([&]{r.frame()["depth_valid_pixels"]=6u;}, "depth frame");
    bad([&]{r.frame()["name"]="";}, "frame name");
    bad([&]{r.frame()["split"]="testing";}, "frame split");
    bad([&]{r.frame()["split"]="holdout";}, "no training");
    for (Json v : {Json(0u),Json(4097u),Json(-1),Json(3.0),Json(true),Json(uint64_t(-1))})
        bad([&]{r.frame()["camera"]["width"]=v;}, "Masked CLI:");
    bad([&]{r.frame().erase("prepared_mask");}, "mask presence");
    bad([&]{r.mask()["dtype"]="float16";}, "unsupported plane dtype");
    bad([&]{r.frame()["roi"]["dtype"]="uint8";}, "ROI requires");
    bad([&]{r.mask()["layout"]="1HW";}, "contiguous HW");
    bad([&]{r.mask()["shape"]={3u,2u};}, "contiguous HW");
    bad([&]{r.mask()["shape"]={1u,2u,3u};}, "contiguous HW");
    bad([&]{r.mask()["shape"]={2.0,3.0};}, "unsigned integer");
    bad([&]{r.mask()["bytes"]=23u;}, "byte extent");
    bad([&]{r.mask()["bytes"]="24";}, "unsigned integer");
    bad([&]{r.mask().erase("layout");}, "metadata fields");
    bad([&]{r.mask()["invert"]=true;}, "metadata fields");
    for (std::string name : {"", ".", "..", "../mask.f32", "/mask.f32", "a/b", "a\\b", "C:mask", "mask:stream"})
        bad([&]{r.mask()["file"]=name;}, "direct child");
    bad([&]{r.mask()["file"]=std::string("a\0b",3);}, "direct child");
    bad([&]{r.mask()["file"]=std::string(161,'x');}, "direct child");
    for (std::string sha : std::array<std::string,4>{"", std::string(63,'0'),std::string(64,'A'),std::string(64,'g')})
        bad([&]{r.mask()["sha256"]=sha;}, "SHA256");
    bad([&]{r.mask()["file"]="dataset.json";}, "aliased payload");
    bad([&]{r.mask()["file"]="rgb.f32";}, "aliased payload");
    bad([&]{r.mask()["file"]="RGB.F32";}, "aliased payload");
    bad([&]{r.manifest["frames"]=Json::array();for(unsigned i=0;i<257;++i)r.manifest["frames"].push_back(original["frames"][0]);}, "excessive frame count");
    bad([&]{r.frame()["roi"]["file"]="mask.f32";}, "aliased payload");
    bad([&]{r.manifest["frames"].push_back(r.frame());}, "frame name");
    bad([&]{auto f=r.frame(); f["name"]="different";r.manifest["frames"].push_back(f);}, "aliased payload");
    r.manifest=original;
    for (auto mode : {"none","alpha-consistent"}) {
        r.config=mc::parse({{"--mask-mode",mode}});
        if (mode==std::string_view("none")) {
            refuse([&]{r.load();}, "mask presence"); r.frame().erase("prepared_mask");
        }
        r.frame().erase("roi"); refuse([&]{r.load();}, "real ROI"); r.manifest=original;
    }
    r.config=mc::parse({{"--mask-mode","segment"}});
    for (mc::Limits limits : {mc::Limits{0,64,128}, {257,64,128}, {256,0,128}, {256,1ull<<32,128}, {256,64,0}, {256,64,1ull<<32}})
        refuse([&]{r.load(limits);}, "invalid limits");
    r.reads=0; refuse([&]{r.load({256,23,48});}, "byte budget"); check(r.reads==0,"per plane cap before reads");
    refuse([&]{r.load({256,24,47});}, "byte budget"); check(r.reads==0,"aggregate cap before reads");
    check(r.load({256,24,48}).size()==1, "exact byte limits accepted");
    refuse([&]{mc::load(r.manifest,"relative",r.config,read,hash);}, "canonical absolute");
    refuse([&]{mc::load(r.manifest,r.dir/"dataset.json",r.config,{},hash);}, "trusted IO");
}
void multiple_frames(Rig& r) {
    const auto original=r.manifest;
    auto second=r.frame();second["name"]="second-frame";second["split"]="holdout";
    second["camera"]["height"]=3u;second["camera"]["width"]=2u;
    for (const char* key : {"rgb","rgb8"}) {
        const auto old=second[key].get<std::string>(), next="second-"+old;
        fs::copy_file(r.dir/old,r.dir/next);second[key]=next;
    }
    for (const char* key : {"prepared_mask","roi"}) {
        const auto old=second[key]["file"].get<std::string>(), next="second-"+old;
        auto data=read(r.dir/old);const uint32_t marker=0x3f400000u;
        std::memcpy(data.data(),&marker,4);write(r.dir/next,data);
        second[key]["file"]=next;second[key]["sha256"]=hash(data);second[key]["shape"]={3u,2u};
    }
    r.manifest["frames"].push_back(second);
    const auto result=r.load();
    check(result.size()==2 && result[1].height==3 && result[1].width==2, "ordered camera dimensions");
    check(result[1].mask->words[0]==.75f && result[1].roi->words[0]==.75f, "mask/ROI associated with second frame");
    check(std::bit_cast<uint32_t>(result[0].mask->words[0])==0x80000000u, "first frame retains own bytes");
    r.manifest=original;
}
void corruptions(Rig& r) {
    const auto original=r.manifest;
    const auto p=r.dir/"mask.f32"; const auto saved=read(p);
    auto changed=saved;changed[8]^=std::byte{1};write(p,changed);
    refuse([&]{r.load();}, "checksum");
    for (size_t n=0;n<saved.size();++n) {
        write(p,{saved.begin(),saved.begin()+n});
        refuse([&]{r.load();}, "truncated or oversized");
    }
    changed=saved;changed.push_back(std::byte{0});write(p,changed);
    refuse([&]{r.load();}, "fixture read bound");
    for (uint32_t bits : {0x7f800000u,0xff800000u,0x7fc00001u,0x7f800001u}) {
        changed=saved;std::memcpy(changed.data(),&bits,4);write(p,changed);r.mask()["sha256"]=hash(changed);
        refuse([&]{r.load();}, "nonfinite prepared");
    }
    write(p,saved);r.manifest=original;
    const auto bp=r.dir/"mask.bool"; const auto bs=read(bp);
    changed=bs;changed[0]=std::byte{2};write(bp,changed);r.type("mask.bool","bool8");
    refuse([&]{r.load();}, "literal 0 or 1");write(bp,bs);r.manifest=original;
    fs::rename(p,r.dir/"mask.saved");fs::create_symlink("mask.saved",p);
    refuse([&]{r.load();}, "never a symlink");fs::remove(p);fs::rename(r.dir/"mask.saved",p);
    fs::create_hard_link(p,r.dir/"mask.hardlink");
    refuse([&]{r.load();}, "hard-linked");fs::remove(r.dir/"mask.hardlink");
    const auto rp=r.dir/"roi.f32", backup_roi=fs::path(r.dir/"roi.saved");
    fs::rename(rp,backup_roi);fs::create_directory(rp);
    refuse([&]{r.load();}, "existing regular file");fs::remove(rp);fs::rename(backup_roi,rp);
    auto roi_bytes=read(rp);const auto roi_saved=roi_bytes;
    const uint32_t nan=0x7fc00001u;std::memcpy(roi_bytes.data(),&nan,4);write(rp,roi_bytes);
    r.frame()["roi"]["sha256"]=hash(roi_bytes);
    refuse([&]{r.load();}, "nonfinite prepared");write(rp,roi_saved);r.manifest=original;
    auto accepted=r.load();const auto before=accepted[0].mask->words;
    refuse([&]{accepted=mc::load(r.manifest,r.dir/"dataset.json",r.config,
        [&](const fs::path&,uint64_t)->std::vector<std::byte>{throw std::runtime_error("injected stable descriptor refusal");},hash);}, "stable descriptor");
    check(std::memcmp(before.data(),accepted[0].mask->words.data(),saved.size())==0, "exception preserves previous caller result");
    size_t reads=0;
    refuse([&]{accepted=mc::load(r.manifest,r.dir/"dataset.json",r.config,
        [&](const fs::path& f,uint64_t n){if (++reads==2)throw std::runtime_error("injected late read refusal");return read(f,n);},hash);}, "late read");
    check(std::memcmp(before.data(),accepted[0].mask->words.data(),saved.size())==0, "late failure publishes no partial frame");
    check(read(p)==saved && read(bp)==bs, "sources restored byte-for-byte; loader never mutated them");
}
} // namespace
int main(int argc,char** argv) {
    try {
        if (argc!=3) throw std::runtime_error("usage: test FIXTURE_DIR NEW_EMPTY_TEMP_DIR");
        if (!fs::is_empty(argv[2])) throw std::runtime_error("test scratch must be empty");
        arguments(); admission_and_recipe();
        Rig r(argv[1],argv[2]); payloads(r); metadata_refusals(r); multiple_frames(r); corruptions(r);
        std::cout << checks << " CPU masked CLI checks passed; no Vulkan/GPU/training executed\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "After " << checks << " checks: " << e.what() << '\n'; return 1; }
}
