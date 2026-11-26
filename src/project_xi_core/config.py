"""Shared data locations and state-inference defaults."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


PROJECT_ROOT = PACKAGE_DIR.parent


DATA_DIR = PROJECT_ROOT


REQUIRED_ASSETS = ["SPX", "TLT"]


OPTIONAL_ASSETS = ["HYG", "XLF", "GOLD", "SILVER", "OIL", "SHY", "LQD", "USO", "VIX", "IEF", "DXY"]


LATENT_DIM = 3


DEFAULT_LATENT_DIM = LATENT_DIM


DEFAULT_REGIME_COUNT = 2


IMM_REFINE_TRANSITIONS = False


IMM_REFINEMENT_STEPS = 0


IMM_REGIME_LIKELIHOOD_FEATURES = (
    "sig_spx",
    "d_sig_spx",
    "rv_spx_21",
    "rv_spx_63",
    "log_vix",
    "dvix",
    "vix_chg_5d",
    "imp_garch",
)


IMM_STRESS_OBSERVATION_SCALE = 2.0


INVESTABLE_RETURN_PROXIES = {"OIL": "USO"}
