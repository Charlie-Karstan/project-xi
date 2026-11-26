"""Locate and authenticate the exact inputs to the research reproduction."""

import hashlib
from pathlib import Path

from .paths import DATA_DIR, REPOSITORY_ROOT


CHECKSUMS = REPOSITORY_ROOT / "provenance/CHECKSUMS.sha256"


def checksum_entries():
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            digest, relative = line.split(maxsplit=1)
            yield digest, Path(relative)


def input_path(relative: Path) -> Path:
    if relative.parts[0] == "data":
        return DATA_DIR.joinpath(*relative.parts[1:])
    return REPOSITORY_ROOT / relative


def missing_inputs() -> list[Path]:
    return [
        relative for _, relative in checksum_entries()
        if relative.parts[0] == "data" and not input_path(relative).is_file()
    ]


def require_research_inputs() -> None:
    missing = missing_inputs()
    if missing:
        names = ", ".join(str(path.relative_to("data")) for path in missing[:3])
        raise FileNotFoundError(
            f"Research inputs are incomplete in {DATA_DIR} "
            f"({len(missing)} missing, including {names}). Supply the exact bundle "
            "using XI_DATA_DIR or run 'make demo' without market data."
        )


def verify_artifacts() -> None:
    require_research_inputs()
    for expected, relative in checksum_entries():
        if hashlib.sha256(input_path(relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {relative}")


def checked_artifact_bytes(relative: str) -> bytes:
    """Verify the bytes to be parsed against the repository's pinned digest."""
    relative_path = Path(relative)
    hashes = {path: digest for digest, path in checksum_entries()}
    payload = input_path(relative_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes[relative_path]:
        raise ValueError(f"Checksum mismatch: {relative}")
    return payload
