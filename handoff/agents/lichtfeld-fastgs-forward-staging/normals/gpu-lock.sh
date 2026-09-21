#!/bin/bash
# usage: gpu-lock.sh <cmd...>  -- takes the Mac GPU lock (poll 20 s, up to 40 min), runs cmd, releases.
LOCK=/Users/ben/work/.lichtfeld-mac-gpu.lock
for i in $(seq 1 120); do mkdir "$LOCK" 2>/dev/null && break; sleep 20; done
if [ ! -d "$LOCK" ] || [ -f "$LOCK/owner" ]; then echo "GPU LOCK TIMEOUT"; exit 99; fi
echo $$ > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK"' EXIT
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin
export LFS_MAC_LINKER_FLAGS="-fuse-ld=/usr/bin/ld"
"$@"
