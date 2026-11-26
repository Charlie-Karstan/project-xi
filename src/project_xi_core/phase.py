"""Phase mechanics from adapted Ξ surface coordinates."""

import numpy as np
import pandas as pd

from .state_adapter import adapter_diagnostics, fit_state_surface_adapter, transform_state_to_surface


# 6) Phase Φ_t ∈ [-3,3] from adapted surface state
# =====================

def compute_phase(z_hat, z_hat_fit=None, latent_dim=None, adapter=None, verbose=True, return_details=False):
    z_cols = [c for c in z_hat.columns if c.startswith("z") and c[1:].isdigit()]
    if latent_dim is None:
        latent_dim = len(z_cols)
    if z_hat_fit is None:
        z_hat_fit = z_hat
    old_phi = None
    if "z1" in z_hat and "z2" in z_hat:
        old_phi = (3.0 * np.arctan2(z_hat["z2"], z_hat["z1"]) / np.pi).rename("Phi_old_raw_z")

    if adapter is None:
        adapter = fit_state_surface_adapter(z_hat_fit, latent_dim=latent_dim)
    surface_state = transform_state_to_surface(z_hat, adapter)

    Phi = (3.0 * np.arctan2(surface_state["s2"], surface_state["s1"]) / np.pi).rename("Phi")
    phase_components = pd.concat([
        Phi.rename("Phi_t"),
        Phi.shift(1).rename("Phi_tm1"),
        Phi.diff().rename("dPhi"),
        surface_state[["s1", "s2"]],
    ], axis=1)
    Phi_df = phase_components.dropna()

    phase_state = surface_state.join(Phi.rename("Phi_t"), how="left")
    phase_state["Phi_tm1"] = phase_state["Phi_t"].shift(1)
    phase_state["dPhi"] = phase_state["Phi_t"].diff()
    if old_phi is not None:
        phase_state["Phi_old_raw_z"] = old_phi

    diagnostics = adapter_diagnostics(surface_state, adapter)
    diagnostics["phase_nan_count"] = int(phase_components.isna().sum().sum())
    diagnostics["phase_nan_by_column"] = {
        column: int(value) for column, value in phase_components.isna().sum().items()
    }
    if old_phi is not None and int(latent_dim) == 2:
        aligned = pd.concat([old_phi, Phi], axis=1).dropna()
        diagnostics["old_new_phi_corr"] = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])) if len(aligned) > 2 else np.nan
    else:
        diagnostics["old_new_phi_corr"] = np.nan

    if verbose:
        print("State-surface adapter LATENT_DIM:", diagnostics["latent_dim"])
        if diagnostics["explained_variance_ratio"] is not None:
            print("Adapter PCA explained variance ratio:", diagnostics["explained_variance_ratio"])
        print("s1/s2 summary:")
        print(diagnostics["s_summary"])
        print("s1 clip %:", diagnostics["s1_clip_pct"], "| s2 clip %:", diagnostics["s2_clip_pct"], "| any clip %:", diagnostics["any_clip_pct"])
        if diagnostics["cliprate_s1"] > 0.20 or diagnostics["cliprate_s2"] > 0.20:
            print("WARNING: Xi state adapter has high clipping. Surface coordinates may be distorted.")
        print("Adapter/phase NaNs:", diagnostics["nan_count"] + diagnostics["phase_nan_count"])
        if np.isfinite(diagnostics["old_new_phi_corr"]):
            print("Old raw-z Phi vs new surface Phi corr:", diagnostics["old_new_phi_corr"])

    if return_details:
        return Phi, Phi_df, phase_state, adapter, diagnostics
    return Phi, Phi_df


def causal_fill(s, neutral):
    s = s.copy()
    s = s.ffill()
    s = s.fillna(neutral)
    return s
