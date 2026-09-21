#!/usr/bin/env python3
"""Read-only reference discovery. SSH calls have a hard ten-second wall timeout.

No shell startup, services, installs, VM/container startup, env dumps, passwords,
private keys, agent forwarding, host-key acceptance, or known_hosts changes.
Only explicit aliases already present in ~/.ssh/config can be probed.
"""
import argparse
import base64
import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "ConnectTimeout=5", "-o", "ConnectionAttempts=1",
               "-o", "UpdateHostKeys=no", "-o", "ControlMaster=no",
               "-o", "ControlPath=none", "-o", "ForwardAgent=no",
               "-o", "ClearAllForwardings=yes", "-o", "PermitLocalCommand=no"]


def configured_aliases():
    config = Path.home() / ".ssh/config"
    if not config.exists():
        return set()
    # Do not emit config contents, identity paths, proxy commands or credentials.
    aliases = set()
    for line in config.read_text().splitlines():
        if re.match(r"^\s*Host\s+", line, re.I):
            aliases.update(x for x in line.split()[1:] if re.fullmatch(r"[\w.-]+", x))
    return aliases


def ssh(host, command):
    if host not in configured_aliases():
        raise ValueError("Host must be an explicit existing SSH alias")
    try:
        r = subprocess.run(["ssh", *SSH_OPTIONS, host, command],
                           capture_output=True, text=True, timeout=10)
        # SSH banners and error text are not retained: may contain private data.
        error = None
        for marker in ("Connection refused", "Permission denied", "Could not resolve",
                       "Host key verification failed", "Connection timed out", "No route to host"):
            if marker in r.stderr.replace('\x00', ''):
                error = marker
        return {"exit_code": r.returncode, "stdout": r.stdout.strip(),
                "error": error, "timeout_seconds": 10}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "stdout": "", "error": "wall_timeout",
                "timeout_seconds": 10}


def probe(host):
    if host == "scanstation2":
        script = (HERE / "host_probe.py").read_bytes()
        encoded = base64.b64encode(script).decode()
        result = ssh(host, 'python -c "import base64;exec(base64.b64decode(\'' + encoded + '\'))"')
        raw = result.pop("stdout")
        if result["exit_code"] == 0:
            try:
                result["observations"] = json.loads(raw)
            except json.JSONDecodeError:
                result["error"] = "non_json_output_discarded"
        result["probe_sha256"] = hashlib.sha256(script).hexdigest()
    else:
        result = ssh(host, "nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader")
        raw = result.pop("stdout")
        if result["exit_code"] == 0:
            # Only retain recognized GPU CSV rows, not shell banners.
            result["gpu"] = [s for s in raw.splitlines() if re.fullmatch(
                r"[\w ().-]+,\s*[0-9.]+,\s*[0-9.]+", s)]
    return {"host_alias": host, **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", nargs="+", default=["scanstation2", "hostinger-gpu"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(probe, args.hosts))
    data = {"captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "discovery": "explicit host aliases in ~/.ssh/config; configuration values not retained",
            "policy": "read-only SSH; <=10 seconds per invocation; no installations/services/VM startup",
            "local_nvcc": shutil.which("nvcc"), "hosts": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
