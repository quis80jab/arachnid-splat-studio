#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv39/bin/python harness/reproduce.py
