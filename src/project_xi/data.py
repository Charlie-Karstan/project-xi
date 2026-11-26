"""Load the portable frozen inputs used by the reference model."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import PROCESSED_DATA_DIR


def _dates(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(values, dtype="int64").astype("datetime64[ns]"))


def load_state_model_inputs() -> dict:
    archive = np.load(PROCESSED_DATA_DIR / "state_model_inputs.npz", allow_pickle=False)
    index = _dates(archive["dates"])
    frame = lambda key: pd.DataFrame(archive[key], index=index, columns=["s1", "s2"])
    validation_start = pd.Timestamp(str(archive["validation_start"]))
    validation_end = pd.Timestamp(str(archive["validation_end"]))
    research_start = pd.Timestamp(str(archive["research_test_start"]))
    research_end = pd.Timestamp(str(archive["research_test_end"]))
    return {
        "state": frame("state"),
        "state_raw": frame("state_raw"),
        "phase_metrics": np.asarray(archive["phase_metrics"], float),
        "validation_dates": index[(index >= validation_start) & (index <= validation_end)],
        "research_dates": index[(index >= research_start) & (index <= research_end)],
        "linear": frame("linear"),
        "v25": frame("v25"),
        "strong": frame("strong"),
    }


def load_economic_inputs() -> dict:
    archive = np.load(PROCESSED_DATA_DIR / "economic_inputs.npz", allow_pickle=False)
    dates = _dates(archive["dates"])
    assets = [str(value) for value in archive["assets"]]
    state_dates = _dates(archive["state_dates"])
    frame = lambda key: pd.DataFrame(archive[key], index=dates, columns=assets)
    metadata = json.loads((PROCESSED_DATA_DIR / "economic_inputs.json").read_text())
    return {
        "dates": dates,
        "assets": assets,
        "returns": frame("returns"),
        "target": frame("target"),
        "volatility": frame("volatility"),
        "target_vol": pd.Series(archive["target_vol"], index=dates, name="target_vol"),
        "p_stress": pd.Series(archive["p_stress"], index=dates, name="p_stress"),
        "transition_size": pd.Series(archive["transition_size"], index=state_dates, name="transition_size"),
        "evaluation_dates": _dates(archive["paper_dates"]),
        "core_build_dates": _dates(archive["core_build_dates"]),
        "incumbent_response": frame("incumbent_response"),
        "start_end_reference": frame("start_end_reference"),
        "metadata": metadata,
    }


def load_benchmark_endpoints() -> dict:
    archive = np.load(PROCESSED_DATA_DIR / "benchmark_endpoints.npz", allow_pickle=False)
    index = _dates(archive["dates"])
    return {
        "ALTERNATIVE_XI": pd.DataFrame(archive["v25"], index=index, columns=["s1", "s2"]),
        "XI_GEODESIC_CHART": pd.DataFrame(archive["geodesic"], index=index, columns=["s1", "s2"]),
    }
