"""State-to-surface adapter for Project ξ.

Maps the IMM latent state z_hat_t in R^{n_z} into the 2D Ξ surface domain.
"""

import numpy as np
import pandas as pd

_EPS = 1e-12


def latent_columns(z_hat):
    return [c for c in z_hat.columns if c.startswith("z") and c[1:].isdigit()]


def fit_state_surface_adapter(z_hat_fit, latent_dim=None):
    z_cols = latent_columns(z_hat_fit)
    if latent_dim is None:
        latent_dim = len(z_cols)
    z_cols = [f"z{i+1}" for i in range(int(latent_dim))]
    Z = z_hat_fit.loc[:, z_cols].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if Z.empty:
        raise ValueError("Cannot fit state-surface adapter on empty z_hat_fit.")

    m_z = Z.mean(axis=0).values
    Zc = Z.values - m_z
    explained_variance_ratio = None

    if int(latent_dim) == 2:
        P = np.eye(2, dtype=float)
        q_fit = Zc @ P.T
    else:
        try:
            _, singular_values, Vt = np.linalg.svd(Zc, full_matrices=False)
            if Vt.shape[0] < 2:
                raise ValueError("SVD returned fewer than 2 adapter components")
            P = Vt[:2, :]
            total_var = float(np.sum(singular_values ** 2))
            explained_variance_ratio = (
                (singular_values[:2] ** 2) / max(total_var, _EPS)
            ).astype(float)
        except Exception:
            P = np.zeros((2, int(latent_dim)), dtype=float)
            P[0, 0] = 1.0
            P[1, 1 if int(latent_dim) > 1 else 0] = 1.0
        q_fit = Zc @ P.T

    scale = np.nanpercentile(np.abs(q_fit), 95, axis=0) + _EPS
    scale = np.where(np.isfinite(scale) & (scale > _EPS), scale, 1.0)

    return {
        "latent_dim": int(latent_dim),
        "z_cols": z_cols,
        "m_z": m_z,
        "P": P,
        "scale": scale.astype(float),
        "explained_variance_ratio": explained_variance_ratio,
    }


def transform_state_to_surface(z_hat, adapter):
    z_cols = adapter["z_cols"]
    Z = z_hat.loc[:, z_cols].astype(float)
    q = (Z.values - adapter["m_z"]) @ adapter["P"].T
    raw = 3.0 * q / adapter["scale"]
    s = np.clip(raw, -3.0, 3.0)
    out = pd.DataFrame(s, index=z_hat.index, columns=["s1", "s2"])
    out["s1_raw"] = raw[:, 0]
    out["s2_raw"] = raw[:, 1]
    out["s_clipped"] = (
        np.isclose(out["s1"].abs(), 3.0) | np.isclose(out["s2"].abs(), 3.0)
    )
    return out


def adapter_diagnostics(surface_state, adapter):
    s = surface_state[["s1", "s2"]]
    s1_clip = float((np.isclose(s["s1"].abs(), 3.0)).mean())
    s2_clip = float((np.isclose(s["s2"].abs(), 3.0)).mean())
    clipped = {
        "cliprate_s1": s1_clip,
        "cliprate_s2": s2_clip,
        "s1_clip_pct": s1_clip * 100.0,
        "s2_clip_pct": s2_clip * 100.0,
        "any_clip_pct": float(surface_state["s_clipped"].mean() * 100.0) if "s_clipped" in surface_state else np.nan,
    }
    return {
        "latent_dim": adapter["latent_dim"],
        "P_shape": tuple(adapter["P"].shape),
        "scale": adapter["scale"].copy(),
        "explained_variance_ratio": adapter.get("explained_variance_ratio"),
        "s_summary": s.agg(["min", "max", "mean", "std"]),
        **clipped,
        "nan_count": int(surface_state[["s1", "s2"]].isna().sum().sum()),
    }
