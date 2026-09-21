#!/bin/bash
# usage: lock.sh acquire|release
L=/Users/ben/work/.lichtfeld-mac-gpu.lock
if [ "$1" = acquire ]; then
  for i in $(seq 1 120); do
    if mkdir "$L" 2>/dev/null; then echo $PPID > "$L/owner"; echo "acquired $(date +%T) try $i"; exit 0; fi
    sleep 20
  done
  echo "lock timeout"; exit 1
else
  rm -f "$L/owner"; rmdir "$L" 2>/dev/null && echo "released $(date +%T)"
fi
