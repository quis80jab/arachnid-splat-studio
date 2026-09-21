#!/bin/bash
# Deploy the reviewed, tested integration source (tracked glass/ files only) into the
# LIVE Studio directory under an idle admission, with backups, then restart gracefully.
# Never touches workspace/ data. Usage: deploy-live.sh <integration-worktree> <live-dir>
set -euo pipefail
SRC="$1/glass"; LIVE="$2"; BASE="codex/studio-apple-handoff-20260921"
STAMP=$(date -u +%Y%m%dT%H%M%SZ); BK="$LIVE/workspace/backups/integration-$STAMP"; LOG="$LIVE/workspace/deploy-integration-$STAMP.log"
exec > >(tee -a "$LOG") 2>&1
echo "== deploy $STAMP =="
PID=$(lsof -nP -iTCP:8798 -sTCP:LISTEN | tail -1 | awk '{print $2}'); echo "live pid: $PID"; [ -n "$PID" ] || { echo "no live server"; exit 2; }
[ "$(lsof -p $PID | awk '$4=="cwd"{print $9}')" = "$LIVE" ] || { echo "pid $PID is not the live dir server"; exit 2; }
# 1. idle admission: no server children (native/python jobs), no active jobs reported
[ "$(pgrep -P $PID | wc -l | tr -d ' ')" = "0" ] || { echo "BLOCKED: live server has child processes"; pgrep -lP $PID; exit 3; }
for r in /api/source-import /api/model-nodes/runs /api/reconstruction/jobs /api/reconstruction/prepare-jobs; do
  n=$(curl -s "http://127.0.0.1:8798$r" | python3 -c "
import json,sys
d=json.load(sys.stdin); items=d.get('jobs') or d.get('runs') or d.get('items') or (d if isinstance(d,list) else [])
print(len([x for x in items if isinstance(x,dict) and str(x.get('status') or x.get('state') or '').lower() in ('processing','running','preparing','training','validating','queued','cancelling')]))")
  echo "$r active=$n"; [ "$n" = "0" ] || { echo "BLOCKED: active jobs on $r"; exit 3; }
done
# 2. workspace document hashes before
python3 - "$LIVE" before <<'PY'
import json,sys,urllib.request,hashlib
live,phase=sys.argv[1],sys.argv[2]
ws=json.load(urllib.request.urlopen('http://127.0.0.1:8798/api/workspaces'))['workspaces']
h={w['id']:hashlib.sha256(urllib.request.urlopen('http://127.0.0.1:8798/api/workspaces/'+w['id']).read()).hexdigest() for w in ws}
open(f'{live}/workspace/deploy-integration-workspaces-{phase}.json','w').write(json.dumps(h,indent=1))
print(phase,'workspace docs',len(h))
PY
# 3. backup + copy tracked changed files
mkdir -p "$BK"; cd "$1"
FILES=$(git diff --name-only $BASE..HEAD | sed 's#^glass/##')
for f in $FILES; do
  if [ -e "$LIVE/$f" ]; then mkdir -p "$BK/$(dirname "$f")"; cp -p "$LIVE/$f" "$BK/$f"; fi
  mkdir -p "$LIVE/$(dirname "$f")"; cp -p "$SRC/$f" "$LIVE/$f"; echo "copied $f"
done
echo "backup: $BK"
# 4. graceful restart
kill -TERM "$PID"; for i in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
kill -0 "$PID" 2>/dev/null && { echo "server did not stop"; exit 4; }
cd "$LIVE"; nohup /usr/local/bin/node server.mjs > "$LIVE/workspace/server-$STAMP.log" 2>&1 < /dev/null &
disown
for i in $(seq 1 60); do curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8798/ 2>/dev/null | grep -q 200 && break; sleep 0.5; done
NEW=$(lsof -nP -iTCP:8798 -sTCP:LISTEN | tail -1 | awk '{print $2}'); echo "new pid: $NEW"
# 5. verify
curl -s -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8798/
python3 - "$LIVE" after <<'PY'
import json,sys,urllib.request,hashlib
live,phase=sys.argv[1],sys.argv[2]
ws=json.load(urllib.request.urlopen('http://127.0.0.1:8798/api/workspaces'))['workspaces']
h={w['id']:hashlib.sha256(urllib.request.urlopen('http://127.0.0.1:8798/api/workspaces/'+w['id']).read()).hexdigest() for w in ws}
before=json.load(open(f'{live}/workspace/deploy-integration-workspaces-before.json'))
print(phase,'workspace docs',len(h),'unchanged',sum(before.get(k)==v for k,v in h.items()),'of',len(before))
cat=json.load(urllib.request.urlopen('http://127.0.0.1:8798/api/catalog'))['items']; print('catalog items',len(cat))
cn=json.load(urllib.request.urlopen('http://127.0.0.1:8798/api/custom-nodes')); print('custom-nodes route ok, types',len(cn.get('types',[])))
ap=json.load(urllib.request.urlopen('http://127.0.0.1:8798/api/lichtfeld/apple')); print('apple available',ap.get('available'))
PY
echo "== done =="
