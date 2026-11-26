"""Student-t switching Kalman / IMM mechanics."""

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .config import (
    DEFAULT_LATENT_DIM,
    DEFAULT_REGIME_COUNT,
    IMM_REGIME_LIKELIHOOD_FEATURES,
    IMM_REFINEMENT_STEPS,
    IMM_REFINE_TRANSITIONS,
    IMM_STRESS_OBSERVATION_SCALE,
)


# 5) Switching Kalman : IMM Interface
# =====================

def student_t_logpdf(e: np.ndarray, S: np.ndarray, nu: float) -> float:
    d = e.shape[0]
    try:
        Sinv = np.linalg.inv(S)
        sign, logdet = np.linalg.slogdet(S)
    except np.linalg.LinAlgError:
        Sinv = np.linalg.pinv(S)
        sign, logdet = np.linalg.slogdet(S + 1e-9*np.eye(d))
    if (not np.isfinite(sign)) or (not np.isfinite(logdet)) or (sign <= 0):
        sign, logdet = np.linalg.slogdet(S + 1e-6*np.eye(d))
        if (not np.isfinite(sign)) or (not np.isfinite(logdet)) or (sign <= 0):
            return -1e12

    q = float(e.T @ Sinv @ e)
    if not np.isfinite(q):
        return -1e12

    c = gammaln((nu + d) / 2) - gammaln(nu / 2) - 0.5*(d*np.log(nu*np.pi) + logdet)
    return float(c - 0.5*(nu + d)*np.log1p(q/nu))


def rot_F(alpha: float, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return alpha * np.array([[c,-s],[s,c]], dtype=float)


def regime_transition_matrix(rho: float, theta: float, latent_dim: int, tail_phi: float | None = None) -> np.ndarray:
    latent_dim = int(latent_dim)
    if latent_dim < 1:
        raise ValueError("latent_dim must be >= 1")
    if latent_dim == 1:
        return np.array([[float(rho)]], dtype=float)
    F = np.eye(latent_dim, dtype=float) * float(rho if tail_phi is None else tail_phi)
    F[:2, :2] = rot_F(rho, theta)
    return F


def _fallback_H(obs_cols, latent_dim):
    d = len(obs_cols)
    H = np.zeros((d, int(latent_dim)), dtype=float)
    for i, c in enumerate(obs_cols):
        is_vol = ("sig" in c) or ("rv_" in c) or ("d_sig" in c) or ("vix" in c)
        if is_vol and latent_dim >= 2:
            H[i, 1] = 1.0
            H[i, 0] = 0.25
        else:
            H[i, 0] = 1.0
            if latent_dim >= 2:
                H[i, 1] = 0.20 if not is_vol else 1.0
        for j in range(2, int(latent_dim)):
            H[i, j] = 0.05 * np.cos((i + 1) * (j + 1)) + 0.03 * np.sin(i + j + 1)
    return H


def _normalize_H(H):
    return H / np.maximum(np.linalg.norm(H, axis=0, keepdims=True), 1e-12)


def _matrix_scalar_summaries(matrix):
    """Interpretable summaries of a finite covariance-like matrix."""
    values = np.asarray(matrix, dtype=float)
    symmetric = 0.5 * (values + values.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    positive = np.maximum(eigenvalues, 1e-12)
    return {
        "trace": float(np.trace(symmetric)),
        "logdet": float(np.log(positive).sum()),
        "largest_eigenvalue": float(eigenvalues.max()),
        "condition_number": float(positive.max() / positive.min()),
        "frobenius_norm": float(np.linalg.norm(symmetric, ord="fro")),
    }


def imm_switching_kf(
    y: np.ndarray,
    F_list,
    Q_list,
    H,
    R_list,
    nu: float,
    Pi: np.ndarray,
    p0: np.ndarray,
    likelihood_indices=None,
    return_diagnostics=False,
):
    T, d = y.shape
    K = len(F_list)
    n = H.shape[1]

    x_prev = np.zeros((K,n))
    P_prev = np.tile(np.eye(n), (K,1,1))
    p_prev = p0 / p0.sum()

    x_f = np.zeros((T,K,n))
    P_f = np.zeros((T,K,n,n))
    gamma = np.zeros((T,K))
    x_mix = np.zeros((T,n))
    ll = np.zeros((T,K))
    filter_diagnostics = None
    if return_diagnostics:
        regime_matrix_names = (
            "predicted_state_cov",
            "posterior_state_cov",
            "innovation_cov",
            "robust_innovation_cov",
        )
        summary_names = (
            "trace",
            "logdet",
            "largest_eigenvalue",
            "condition_number",
            "frobenius_norm",
        )
        regime_summaries = {
            f"{matrix_name}_{summary_name}": np.full((T, K), np.nan, dtype=float)
            for matrix_name in regime_matrix_names
            for summary_name in summary_names
        }
        for name in (
            "innovation_norm",
            "innovation_mahalanobis",
            "student_t_weight",
            "kalman_gain_frobenius_norm",
            "kalman_gain_largest_singular_value",
        ):
            regime_summaries[name] = np.full((T, K), np.nan, dtype=float)
        innovation_vectors = np.full((T, K, d), np.nan, dtype=float)
        predicted_state_covariances = np.full((T, K, n, n), np.nan, dtype=float)
        regime_prior_probabilities = np.full((T, K), np.nan, dtype=float)
        mixed_summaries = {}
        for prefix in ("mixed_predicted_state_cov", "mixed_posterior_state_cov"):
            for summary_name in summary_names:
                mixed_summaries[f"{prefix}_{summary_name}"] = np.full(T, np.nan, dtype=float)
        for name in (
            "innovation_norm",
            "innovation_mahalanobis",
            "student_t_weight",
            "kalman_gain_frobenius_norm",
            "kalman_gain_largest_singular_value",
        ):
            mixed_summaries[name] = np.full(T, np.nan, dtype=float)
    if likelihood_indices is None:
        likelihood_indices = np.arange(d, dtype=int)
    likelihood_indices = np.asarray(likelihood_indices, dtype=int)
    if likelihood_indices.size == 0:
        raise ValueError("IMM regime likelihood needs at least one observation feature.")

    for t in range(T):
        c_j = Pi.T @ p_prev
        predicted_probability = c_j / np.maximum(c_j.sum(), 1e-300)
        mix_w = (Pi.T * p_prev[None,:]) / np.maximum(c_j[:,None], 1e-300)
        mix_w = np.nan_to_num(mix_w, nan=1.0/K)

        x0j = np.einsum("ji,in->jn", mix_w, x_prev)
        P0j = np.zeros((K,n,n))
        predicted_states_t = np.zeros((K, n), dtype=float)
        predicted_covariances_t = np.zeros((K, n, n), dtype=float)
        for j in range(K):
            for i in range(K):
                dx = (x_prev[i] - x0j[j]).reshape(-1,1)
                P0j[j] += mix_w[j,i] * (P_prev[i] + dx@dx.T)

        for j in range(K):
            F, Q, R = F_list[j], Q_list[j], R_list[j]
            x_pred = F @ x0j[j]
            P_pred = F @ P0j[j] @ F.T + Q
            predicted_states_t[j] = x_pred
            predicted_covariances_t[j] = P_pred

            y_pred = H @ x_pred
            e = y[t] - y_pred
            S = H @ P_pred @ H.T + R

            try:
                Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                Sinv = np.linalg.pinv(S)

            q = float(e.T @ Sinv @ e)
            lam = float((nu + d) / (nu + q + 1e-12))
            lam = float(np.clip(lam, 1e-3, 1.0))

            S_t = H @ P_pred @ H.T + (R / lam)
            if not np.all(np.isfinite(S_t)):
                S_t = np.nan_to_num(S_t, nan=0.0, posinf=1e6, neginf=-1e6)
            S_t = S_t + 1e-9 * np.eye(d)

            try:
                Sinv_t = np.linalg.inv(S_t)
            except np.linalg.LinAlgError:
                Sinv_t = np.linalg.pinv(S_t)

            K_gain = P_pred @ H.T @ Sinv_t
            x_upd = x_pred + K_gain @ e
            I = np.eye(n)
            P_upd = (I - K_gain @ H) @ P_pred @ (I - K_gain @ H).T + K_gain @ (R / lam) @ K_gain.T
            P_upd = 0.5 * (P_upd + P_upd.T)

            x_f[t,j] = x_upd
            P_f[t,j] = P_upd
            if return_diagnostics:
                innovation_vectors[t, j] = e
                predicted_state_covariances[t, j] = P_pred
                for matrix_name, matrix in (
                    ("predicted_state_cov", P_pred),
                    ("posterior_state_cov", P_upd),
                    ("innovation_cov", S),
                    ("robust_innovation_cov", S_t),
                ):
                    for summary_name, value in _matrix_scalar_summaries(matrix).items():
                        regime_summaries[f"{matrix_name}_{summary_name}"][t, j] = value
                regime_summaries["innovation_norm"][t, j] = float(np.linalg.norm(e))
                regime_summaries["innovation_mahalanobis"][t, j] = q
                regime_summaries["student_t_weight"][t, j] = lam
                regime_summaries["kalman_gain_frobenius_norm"][t, j] = float(
                    np.linalg.norm(K_gain, ord="fro")
                )
                regime_summaries["kalman_gain_largest_singular_value"][t, j] = float(
                    np.linalg.svd(K_gain, compute_uv=False)[0]
                )
            # Calm/stress is a volatility regime, while the latent state still
            # consumes the complete observation vector. Scoring regime evidence
            # only on the risk-sensitive subspace avoids multiplying unrelated
            # 28-dimensional density penalties into an overconfident posterior.
            e_likelihood = e[likelihood_indices]
            S_likelihood = S[np.ix_(likelihood_indices, likelihood_indices)]
            ll[t,j] = student_t_logpdf(e_likelihood, S_likelihood, nu)

        logw = np.log(np.maximum(c_j, 1e-300)) + ll[t]
        logw -= np.max(logw)
        w = np.exp(logw)
        den = np.sum(w)
        p_post = np.full(K, 1.0 / K) if (not np.isfinite(den)) or (den <= 0) else w / den

        gamma[t] = p_post
        x_mix[t] = (p_post[:,None] * x_f[t]).sum(axis=0)
        if return_diagnostics:
            regime_prior_probabilities[t] = predicted_probability
            mixed_predicted_state = (
                predicted_probability[:, None] * predicted_states_t
            ).sum(axis=0)
            mixed_predicted_covariance = np.zeros((n, n), dtype=float)
            mixed_posterior_covariance = np.zeros((n, n), dtype=float)
            for j in range(K):
                predicted_delta = (
                    predicted_states_t[j] - mixed_predicted_state
                ).reshape(-1, 1)
                mixed_predicted_covariance += predicted_probability[j] * (
                    predicted_covariances_t[j] + predicted_delta @ predicted_delta.T
                )
                posterior_delta = (x_f[t, j] - x_mix[t]).reshape(-1, 1)
                mixed_posterior_covariance += p_post[j] * (
                    P_f[t, j] + posterior_delta @ posterior_delta.T
                )
            for prefix, matrix in (
                ("mixed_predicted_state_cov", mixed_predicted_covariance),
                ("mixed_posterior_state_cov", mixed_posterior_covariance),
            ):
                for summary_name, value in _matrix_scalar_summaries(matrix).items():
                    mixed_summaries[f"{prefix}_{summary_name}"][t] = value
            for name in (
                "innovation_norm",
                "innovation_mahalanobis",
                "student_t_weight",
                "kalman_gain_frobenius_norm",
                "kalman_gain_largest_singular_value",
            ):
                mixed_summaries[name][t] = float(
                    np.sum(p_post * regime_summaries[name][t])
                )

        x_prev = x_f[t].copy()
        P_prev = P_f[t].copy()
        p_prev = p_post.copy()

    if return_diagnostics:
        filter_diagnostics = {
            "regime_summaries": regime_summaries,
            "mixed_summaries": mixed_summaries,
            "innovation_vectors": innovation_vectors,
            "predicted_state_covariances": predicted_state_covariances,
            "regime_prior_probabilities": regime_prior_probabilities,
        }
        return x_f, P_f, gamma, x_mix, filter_diagnostics
    return x_f, P_f, gamma, x_mix


def _diag_weighted_var(E: np.ndarray, w: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    w = np.asarray(w, float)
    w = w / np.maximum(w.sum(), 1e-12)
    v = (w[:, None] * (E ** 2)).sum(axis=0)
    return np.diag(np.maximum(v, floor))


def _weighted_cov_nd(D: np.ndarray, w: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    w = np.asarray(w, float)
    w = w / np.maximum(w.sum(), 1e-12)
    C = (D.T * w) @ D
    return C + floor * np.eye(C.shape[0])


def _estimate_Pi_from_gamma(gamma: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    T, K = gamma.shape
    N = np.zeros((K, K), float)
    for t in range(1, T):
        N += np.outer(gamma[t-1], gamma[t])
    Pi = N / np.maximum(N.sum(axis=1, keepdims=True), 1e-12)
    Pi = np.maximum(Pi, eps)
    Pi = Pi / Pi.sum(axis=1, keepdims=True)
    return Pi


def run_imm(
    feat_z,
    strict_no_lookahead=True,
    calib_end=None,
    latent_dim=DEFAULT_LATENT_DIM,
    regime_count=DEFAULT_REGIME_COUNT,
    verbose=True,
    refine_transitions=IMM_REFINE_TRANSITIONS,
    refinement_steps=IMM_REFINEMENT_STEPS,
    regime_likelihood_features=IMM_REGIME_LIKELIHOOD_FEATURES,
    stress_observation_scale=IMM_STRESS_OBSERVATION_SCALE,
):
    latent_dim = int(latent_dim)
    regime_count = int(regime_count)
    if regime_count not in {1, 2}:
        raise ValueError("regime_count must be 1 (Kalman ablation) or 2 (production IMM).")
    # The IMM observation vector is the complete standardized cross-asset feature
    # system produced by features.py. Previous versions searched for obsolete names
    # and silently fell back to the first five columns, excluding several intended
    # volatility, credit, curve, dollar, and commodity measurements.
    obs_cols = list(feat_z.columns)
    if len(obs_cols) < max(2, latent_dim):
        raise ValueError(
            f"IMM needs at least max(2, LATENT_DIM) observation features; got {len(obs_cols)}."
        )

    feat_used = feat_z[obs_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    idx = feat_used.index
    idx_fit = idx[idx <= calib_end] if strict_no_lookahead else idx

    Yobs = feat_used.values
    Yfit = feat_used.loc[idx_fit].values
    d = Yobs.shape[1]
    requested_regime_features = list(regime_likelihood_features)
    regime_likelihood_features = [
        column for column in requested_regime_features if column in obs_cols
    ]
    if len(regime_likelihood_features) < 2:
        regime_likelihood_features = list(obs_cols)
    likelihood_indices = np.asarray(
        [obs_cols.index(column) for column in regime_likelihood_features],
        dtype=int,
    )

    if Yfit.shape[0] < 50:
        H = _fallback_H(obs_cols, latent_dim)
    else:
        Yc = Yfit - Yfit.mean(axis=0, keepdims=True)
        try:
            _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
            if Vt.shape[0] < latent_dim:
                raise ValueError("SVD returned fewer components than LATENT_DIM")
            H = Vt[:latent_dim].T
        except Exception:
            H = _fallback_H(obs_cols, latent_dim)
    H = _normalize_H(H)

    F0 = regime_transition_matrix(0.985, 0.06, latent_dim, tail_phi=0.985)
    F1 = regime_transition_matrix(0.970, 0.16, latent_dim, tail_phi=0.970)

    K = regime_count
    p0 = np.array([1.0], float) if K == 1 else np.array([0.7, 0.3], float)
    R0 = np.eye(d) * 1.0
    R1 = np.eye(d) * float(stress_observation_scale)
    Q0 = np.eye(latent_dim) * 1e-3
    Q1 = np.eye(latent_dim) * 5e-3
    Pi_prior = np.array([[0.98, 0.02],
                         [0.05, 0.95]], float)
    Pi = np.ones((1, 1), dtype=float) if K == 1 else Pi_prior.copy()

    Y_refine = Yfit if strict_no_lookahead else Yobs

    for _ in range(int(refinement_steps)):
        F_list = [F0] if K == 1 else [F0, F1]
        Q_list = [Q0] if K == 1 else [Q0, Q1]
        R_list = [R0] if K == 1 else [R0, R1]
        x_f_fit, P_f_fit, gamma_fit, x_mix_fit = imm_switching_kf(
            Y_refine,
            F_list,
            Q_list,
            H,
            R_list,
            nu=6.0,
            Pi=Pi,
            p0=p0,
            likelihood_indices=likelihood_indices,
        )

        # Regime parameters must be estimated from their own filtered states.
        # Using the mixed state for both regimes makes the high-variance regime
        # absorb common residuals and can collapse calm/stress identification.
        E0 = Y_refine - (H @ x_f_fit[:, 0].T).T
        R0 = _diag_weighted_var(E0, gamma_fit[:, 0], floor=1e-5)

        dZ0 = x_f_fit[1:, 0] - (x_f_fit[:-1, 0] @ F0.T)
        Q0 = _weighted_cov_nd(dZ0, gamma_fit[1:, 0], floor=1e-7)
        if K == 2:
            E1 = Y_refine - (H @ x_f_fit[:, 1].T).T
            R1 = _diag_weighted_var(E1, gamma_fit[:, 1], floor=1e-5)
            dZ1 = x_f_fit[1:, 1] - (x_f_fit[:-1, 1] @ F1.T)
            Q1 = _weighted_cov_nd(dZ1, gamma_fit[1:, 1], floor=1e-7)
            if refine_transitions:
                Pi_candidate = _estimate_Pi_from_gamma(gamma_fit, eps=1e-4)
                # Preserve the persistent-regime prior instead of allowing the
                # approximate marginal-count update to erase stress persistence.
                Pi = 0.75 * Pi_prior + 0.25 * Pi_candidate
                Pi = Pi / Pi.sum(axis=1, keepdims=True)
            else:
                Pi = Pi_prior.copy()
        else:
            Pi = np.ones((1, 1), dtype=float)

    F_list = [F0] if K == 1 else [F0, F1]
    Q_list = [Q0] if K == 1 else [Q0, Q1]
    R_list = [R0] if K == 1 else [R0, R1]
    x_f, P_f, gamma, x_mix, filter_internal = imm_switching_kf(
        Yobs,
        F_list,
        Q_list,
        H,
        R_list,
        nu=6.0,
        Pi=Pi,
        p0=p0,
        likelihood_indices=likelihood_indices,
        return_diagnostics=True,
    )

    if K == 1:
        gamma_df = pd.DataFrame(
            {"p_calm": np.ones(len(idx)), "p_stress": np.zeros(len(idx))},
            index=idx,
        )
        gamma_df["regime_entropy"] = 0.0
    else:
        gamma_df = pd.DataFrame(gamma, index=idx, columns=["p_calm", "p_stress"])
        gamma_df["regime_entropy"] = -np.sum(
            gamma * np.log(np.maximum(gamma, 1e-12)),
            axis=1,
        ) / np.log(K)
    z_cols = [f"z{i+1}" for i in range(latent_dim)]
    z_hat = pd.DataFrame(x_mix, index=idx, columns=z_cols)
    z_hat["z_norm"] = np.sqrt((z_hat[z_cols] ** 2).sum(axis=1))
    state_uncertainty = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        mixed_cov = np.zeros((latent_dim, latent_dim), dtype=float)
        for j in range(K):
            delta = (x_f[t, j] - x_mix[t]).reshape(-1, 1)
            mixed_cov += gamma[t, j] * (P_f[t, j] + delta @ delta.T)
        state_uncertainty[t] = np.sqrt(max(float(np.trace(mixed_cov)), 0.0))
    z_hat["state_uncertainty"] = state_uncertainty
    regime_labels = ["calm"] if K == 1 else ["calm", "stress"]
    confidence_columns = {}
    for metric_name, values in filter_internal["regime_summaries"].items():
        for regime_index, regime_label in enumerate(regime_labels):
            confidence_columns[f"{regime_label}_{metric_name}"] = values[:, regime_index]
    confidence_columns.update(filter_internal["mixed_summaries"])
    imm_confidence_features = pd.DataFrame(confidence_columns, index=idx)
    imm_confidence_features["state_uncertainty"] = state_uncertainty
    imm_confidence_features["regime_entropy"] = gamma_df["regime_entropy"]
    imm_confidence_features["p_stress"] = gamma_df["p_stress"]

    diagnostics = {
        "LATENT_DIM": latent_dim,
        "H_shape": H.shape,
        "K_regimes": K,
        "filter_mode": "single_regime_student_t_kalman" if K == 1 else "two_regime_student_t_IMM",
        "F_shapes": [matrix.shape for matrix in F_list],
        "Q_shapes": [matrix.shape for matrix in Q_list],
        "P_filter_shape": P_f.shape,
        "observation_columns": list(obs_cols),
        "regime_likelihood_columns": list(regime_likelihood_features),
        "stress_observation_scale": float(stress_observation_scale),
        "refine_transitions": bool(refine_transitions),
        "refinement_steps": int(refinement_steps),
        "p_stress_mean": float(gamma_df["p_stress"].mean()),
        "p_stress_median": float(gamma_df["p_stress"].median()),
        "p_stress_q90": float(gamma_df["p_stress"].quantile(0.90)),
        "p_stress_q99": float(gamma_df["p_stress"].quantile(0.99)),
        "stress_active_fraction_p10": float((gamma_df["p_stress"] > 0.10).mean()),
        "stress_occupancy": float((gamma_df["p_stress"] > 0.5).mean()),
        "regime_entropy_mean": float(gamma_df["regime_entropy"].mean()),
        "state_uncertainty_mean": float(z_hat["state_uncertainty"].mean()),
        "confidence_feature_columns": list(imm_confidence_features.columns),
        "process_noise_summaries": [
            _matrix_scalar_summaries(matrix) for matrix in Q_list
        ],
        "observation_noise_summaries": [
            _matrix_scalar_summaries(matrix) for matrix in R_list
        ],
    }
    for column in regime_likelihood_features:
        feature = feat_used[column].reindex(gamma_df.index)
        diagnostics[f"p_stress_corr_{column}"] = float(
            gamma_df["p_stress"].corr(feature)
        )
    if verbose:
        print("IMM LATENT_DIM:", latent_dim, "| K:", K)
        print("IMM H shape:", H.shape)
        print("IMM F shapes:", diagnostics["F_shapes"], "Q shapes:", diagnostics["Q_shapes"], "P_f shape:", P_f.shape)
        print("IMM Pi:", Pi)
        print("IMM regime likelihood features:", diagnostics["regime_likelihood_columns"])
        print(
            "IMM stress occupancy:", diagnostics["stress_occupancy"],
            "| p_stress > 0.10:", diagnostics["stress_active_fraction_p10"],
            "| mean p_stress:", diagnostics["p_stress_mean"],
        )

    return {
        "LATENT_DIM": latent_dim,
        "obs_cols": obs_cols,
        "feat_used": feat_used,
        "idx": idx,
        "idx_fit": idx_fit,
        "Yobs": Yobs,
        "Yfit": Yfit,
        "H": H,
        "F0": F0,
        "F1": F1,
        "K": K,
        "p0": p0,
        "R0": R0,
        "R1": R1,
        "Q0": Q0,
        "Q1": Q1,
        "Pi": Pi,
        "x_f": x_f,
        "P_f": P_f,
        "gamma": gamma,
        "x_mix": x_mix,
        "gamma_df": gamma_df,
        "z_hat": z_hat,
        "imm_confidence_features": imm_confidence_features,
        "imm_internal_diagnostics": {
            "innovation_vectors": filter_internal["innovation_vectors"],
            "predicted_state_covariances": filter_internal["predicted_state_covariances"],
            "regime_prior_probabilities": filter_internal["regime_prior_probabilities"],
        },
        "imm_diagnostics": diagnostics,
    }
