#!/usr/bin/env python3
"""Offline integration checks, using private staging scratch only."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile,unittest
ROOT=Path(__file__).resolve().parent
BASE=(ROOT/'base/train_main.cpp').read_text()
NEW=(ROOT/'candidate/src/training/vulkan/train_main.cpp').read_text()
class PatchContract(unittest.TestCase):
    def test_portable_patch_roundtrips_all_text_and_binary(self):
        with tempfile.TemporaryDirectory(prefix='patch-apply-',dir=ROOT/'verification') as temp:
            root=Path(temp); (root/'src/training/vulkan').mkdir(parents=True)
            (root/'src/training/vulkan/train_main.cpp').write_text(BASE)
            subprocess.run(['git','-C',temp,'apply','--check',str(ROOT/'patches/masked-cli.patch')],check=True,capture_output=True,timeout=20)
            subprocess.run(['git','-C',temp,'apply',str(ROOT/'patches/masked-cli.patch')],check=True,capture_output=True,timeout=20)
            self.assertEqual((root/'src/training/vulkan/train_main.cpp').read_text(),NEW)
            for path in (ROOT/'new').rglob('*'):
                if path.is_file():self.assertEqual((root/path.relative_to(ROOT/'new')).read_bytes(),path.read_bytes(),str(path))
    def test_source_order_and_single_dispatch(self):
        # Structural complement to the executable independent fixture tests.
        self.assertLess(NEW.index('masked_cli::admit('),NEW.index('std::make_unique<Session>'))
        self.assertLess(NEW.index('masked_cli::load('),NEW.index('std::make_unique<Session>'))
        self.assertEqual(NEW.count('return op.masked_loss('),1)
        self.assertIn('auto& loss = mask_config ? masked_loss_for(frame) : mixed',NEW)
        for forbidden in ['prepare_no_resample(', 'background_adjoint(']:self.assertNotIn(forbidden,NEW)
        self.assertIn('masked_image_bridge::StateExtent::RendererActivePrefix',NEW)
        self.assertIn('mask::DType::Float32, masked_photometric::Layout::HWC',NEW)
        # No advertised capability change before parent qualification.
        self.assertEqual(BASE.split('json capabilities() { return ')[1].split('    struct Frame')[0],
                         NEW.split('json capabilities() { return ')[1].split('    struct Frame')[0])
    def test_unmasked_source_expression_and_serialized_bytes(self):
        old=next(x.strip() for x in BASE.splitlines() if x.strip().startswith('const json recipe = '))
        new=next(x.strip() for x in NEW.splitlines() if x.strip().startswith('const json recipe = '))
        expression=old.removeprefix('const json recipe = ').removesuffix(';')
        self.assertEqual(new,'const json recipe = masked_cli::recipe(json'+expression+', mask_config);')
        # Compile exact source expressions independently of Vulkan/trainer main.
        source=r'''
#include "training/vulkan/masked_cli.hpp"
#include <array>
#include <iostream>
using json=nlohmann::json;
namespace masked_cli=lfs::training::vulkan::masked_cli;
#define LFS_MAC_TRAINING_BUILD_ID "same-executable-identity"
int main() {
  unsigned checks=0;
  for (const auto loss_name : {"l1","l2","l1-ssim"})
  for (const auto strategy : {"fixed-count","gradient-refine"})
  for (const float depth_weight : {0.f,.1f})
  for (const float reg : {0.f,.25f})
  for (const float rate : {.1f,1.f}) {
    const float ssim_weight=std::string_view(loss_name)=="l1-ssim"?.2f:0.f;
    const std::array<float,6> rates{rate,rate/2,rate/3,rate/4,rate/5,rate/6};
    const json regularization_config={{"scaleWeight",reg},{"opacityWeight",reg},{"parameterization","activated-mean-raw-gradient"}};
    const json refinement_config=std::string_view(strategy)=="fixed-count"?json(nullptr):json{{"maxGaussians",1000000},{"refineEvery",100},{"growFraction",.02},{"gradientThreshold",.0002},{"pruneOpacity",1.f/255.f},{"selection","max-normalized-screen-gradient-topk-stable-ties"},{"split","pinned-long-axis"}};
    const std::optional<masked_cli::Config> mask_config;
    ORIGINAL
    NEWEXPR
    if (before.dump()!=after.dump())return 1;
    if (before["version"]!=2 || after.contains("masked_loss"))return 2;
    ++checks;
  }
  std::cout<<checks<<" exact original/patched unmasked recipe serializations match\n";
}
'''.replace('ORIGINAL',old.replace('const json recipe','const json before')).replace('NEWEXPR',new.replace('const json recipe','const json after'))
        with tempfile.TemporaryDirectory(prefix='recipe-proof-',dir=ROOT/'verification') as temp:
            root=Path(temp);p=root/'recipe.cpp';p.write_text(source)
            compiler=os.environ.get('CXX','/opt/homebrew/opt/llvm/bin/clang++')
            command=[compiler,'-std=c++23','-Wall','-Wextra','-Werror','-I'+str(ROOT/'new/src'),'-isystem','/opt/homebrew/include',str(p),str(ROOT/'new/src/training/vulkan/masked_cli.cpp'),'-o',str(root/'recipe')]
            if os.uname().sysname=='Darwin':command+=['--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld']
            r=subprocess.run(command,text=True,capture_output=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stderr)
            r=subprocess.run([str(root/'recipe')],text=True,capture_output=True,timeout=10)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertIn('48 exact original/patched unmasked recipe serializations match',r.stdout)
            print(r.stdout.strip())
    def test_fixture_sha_and_literal_bytes(self):
        f=ROOT/'new/tests/fixtures/mac_masked_cli'
        for name,digest in json.loads((f/'SHA256.json').read_text()).items():
            self.assertEqual(hashlib.sha256((f/name).read_bytes()).hexdigest(),digest)
        self.assertEqual((f/'mask.u8').read_bytes(),bytes([0,127,128,250,251,255]))
        self.assertEqual((f/'mask.f32').read_bytes()[:8],bytes.fromhex('0000008001000000'))
if __name__=='__main__':unittest.main(verbosity=2)
