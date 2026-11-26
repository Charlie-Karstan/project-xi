import hashlib

import pytest

from project_xi import inputs


def test_external_bundle_and_missing_data_message(tmp_path, monkeypatch):
    bundle = tmp_path / "local"
    manifest = tmp_path / "CHECKSUMS.sha256"
    relative = "data/raw/example.csv"
    payload = b"Date,Close\n2000-01-03,100\n"
    manifest.write_text(f"{hashlib.sha256(payload).hexdigest()}  {relative}\n")
    monkeypatch.setattr(inputs, "DATA_DIR", bundle)
    monkeypatch.setattr(inputs, "CHECKSUMS", manifest)

    with pytest.raises(FileNotFoundError, match="XI_DATA_DIR"):
        inputs.verify_artifacts()

    local_file = bundle / "raw/example.csv"
    local_file.parent.mkdir(parents=True)
    local_file.write_bytes(payload)
    inputs.verify_artifacts()
    assert inputs.checked_artifact_bytes(relative) == payload

    local_file.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        inputs.checked_artifact_bytes(relative)
