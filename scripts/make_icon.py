# Build AppIcon.icns from the REAL ARACHNID logo (Visual Assets/LOGO/ArachnidWHT_CLR_SQ.png):
# crop the dots-mark band, centre it on the near-black house tile. No redrawing of the mark.
import os, subprocess, sys
from PIL import Image, ImageDraw
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
src = Image.open(os.path.join(root, 'Resources', 'ArachnidWHT_CLR_SQ.png')).convert('RGBA')
band = src.crop((0, 600, src.width, 1400))
bbox = band.getchannel('A').point(lambda a: 255 if a > 20 else 0).getbbox()
mark = band.crop(bbox)
S = 1024; body = 824; off = (S - body) // 2
tile = Image.new('RGBA', (S, S), (0, 0, 0, 0))
mask = Image.new('L', (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle((off, off, off + body, off + body), radius=185, fill=255)
tile.paste(Image.new('RGBA', (S, S), (10, 10, 15, 255)), (0, 0), mask)
w = int(body * 0.72); h = int(mark.height * w / mark.width)
mark = mark.resize((w, h), Image.LANCZOS)
tile.alpha_composite(mark, ((S - w) // 2, (S - h) // 2))
out = os.path.join(root, 'build', 'AppIcon.iconset'); os.makedirs(out, exist_ok=True)
for size in (16, 32, 128, 256, 512):
    tile.resize((size, size), Image.LANCZOS).save(f'{out}/icon_{size}x{size}.png')
    tile.resize((size * 2, size * 2), Image.LANCZOS).save(f'{out}/icon_{size}x{size}@2x.png')
tile.save(os.path.join(root, 'build', 'icon-1024.png'))
subprocess.check_call(['iconutil', '-c', 'icns', out, '-o', os.path.join(root, 'Resources', 'AppIcon.icns')])
print('ok', bbox, w, h)
