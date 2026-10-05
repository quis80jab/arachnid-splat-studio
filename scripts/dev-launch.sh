#!/bin/zsh
# Dev only: relaunch the built app in debug mode, re-seeding the Keychain item from
# STUDIO_PASS (ad-hoc rebuilds change the code hash, so the item is recreated by the new binary).
APP="${0:A:h}/../build/ARACHNID Splat Studio.app"
pkill -TERM -f "ARACHNID Splat Studio.app/Contents/MacOS/ARACHNIDSplatStudio"; sleep 1
if [[ "${1:-}" == "--reseed" ]]; then
  security delete-generic-password -s com.arachnid.splatstudio -a admin@arachnid-splat-studio.vercel.app >/dev/null 2>&1
  export ARACHNID_STUDIO_PASSWORD="$(grep '^STUDIO_PASS=' /Users/ben/arachnid-studio-online/config.env | cut -d= -f2- | tr -d '"'"'")"
fi
nohup "$APP/Contents/MacOS/ARACHNIDSplatStudio" --debug >/dev/null 2>&1 &!
