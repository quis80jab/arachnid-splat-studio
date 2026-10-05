#!/bin/zsh
# Build "ARACHNID Splat Studio.app" (universal arm64+x86_64, ad-hoc signed) + zip.
set -euo pipefail
cd "${0:A:h}"
APP="build/ARACHNID Splat Studio.app"
EXE=ARACHNIDSplatStudio
[[ -f Resources/AppIcon.icns ]] || python3 scripts/make_icon.py
rm -rf "$APP" build/obj; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" build/obj
for arch in arm64 x86_64; do
  swiftc -O -whole-module-optimization -target $arch-apple-macos13.0 \
    -framework AppKit -framework WebKit -framework Security \
    Sources/main.swift -o build/obj/$EXE-$arch
done
lipo -create build/obj/$EXE-arm64 build/obj/$EXE-x86_64 -output "$APP/Contents/MacOS/$EXE"
strip -x "$APP/Contents/MacOS/$EXE"
cp Resources/Info.plist "$APP/Contents/Info.plist"
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
printf 'APPL????' > "$APP/Contents/PkgInfo"
codesign --force --deep --sign - "$APP"
rm -f "build/ARACHNID-Splat-Studio-mac.zip"
ditto -c -k --sequesterRsrc --keepParent "$APP" "build/ARACHNID-Splat-Studio-mac.zip"
du -sh "$APP" build/ARACHNID-Splat-Studio-mac.zip
