#!/usr/bin/env python3
"""Run a bounded command with experiment-local caches and durable provenance."""
import datetime, json, os, pathlib, shlex, signal, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parent
if len(sys.argv) < 4:
    raise SystemExit('usage: run_logged.py LABEL TIMEOUT_SECONDS COMMAND [ARG...]')
label, timeout, *command = sys.argv[1:]
env = os.environ.copy()
env.update(CARGO_HOME=str(ROOT/'cargo-home'), CARGO_TARGET_DIR=str(ROOT/'target'),
           CARGO_BUILD_JOBS='2', CLANG_MODULE_CACHE_PATH=str(ROOT/'module-cache'),
           SWIFT_MODULECACHE_PATH=str(ROOT/'module-cache'), TMPDIR=str(ROOT/'tmp'))
for directory in ('logs', 'cargo-home', 'module-cache', 'tmp'):
    (ROOT/directory).mkdir(exist_ok=True)
record = dict(label=label, command=command, shell=shlex.join(command), cwd=os.getcwd(),
              started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), timeout_seconds=float(timeout),
              environment={k:env[k] for k in ('CARGO_HOME','CARGO_TARGET_DIR','CARGO_BUILD_JOBS','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH','TMPDIR')})
start=time.monotonic()
log_path=ROOT/'logs'/f'{label}.log'
suffix=2
while log_path.exists():
    log_path=ROOT/'logs'/f'{label}-{suffix}.log'
    suffix+=1
record['log_file']=str(log_path.relative_to(ROOT))
with log_path.open('w') as log:
    process=subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        record['exit_code']=process.wait(timeout=float(timeout))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        record.update(exit_code=124, timed_out=True)
record['elapsed_seconds']=time.monotonic()-start
with (ROOT/'commands.jsonl').open('a') as log: log.write(json.dumps(record)+'\n')
print(json.dumps(record, indent=2))
print(log_path.read_text()[-3000:])
raise SystemExit(record['exit_code'])
