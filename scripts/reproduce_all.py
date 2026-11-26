#!/usr/bin/env python3
"""Run all research reproductions in dependency order."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

for script in (
    "reproduce_primary.py",
    "reproduce_state_benchmarks.py",
    "reproduce_state_ablations.py",
    "reproduce_response_ablations.py",
    "reproduce_allocator_ablations.py",
):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
