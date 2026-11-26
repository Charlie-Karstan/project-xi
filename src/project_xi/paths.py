"""Portable repository paths."""

import os
from pathlib import Path

def find_repository_root():
    """Resolve a checkout from source, or the working directory for wheel installs."""
    candidates = [Path(__file__).resolve().parents[2], Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "configs/model.yaml").is_file() and (candidate / "provenance/CHECKSUMS.sha256").is_file():
            return candidate
    raise FileNotFoundError("Run Project Xi from the repository root or one of its subdirectories.")


REPOSITORY_ROOT = find_repository_root()
DATA_DIR = Path(os.environ.get("XI_DATA_DIR", REPOSITORY_ROOT / "data")).expanduser().resolve()
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REFERENCE_DATA_DIR = DATA_DIR / "reference"
OUTPUT_DIR = REPOSITORY_ROOT / "outputs"
REPRODUCED_OUTPUT_DIR = OUTPUT_DIR / "reproduced"
