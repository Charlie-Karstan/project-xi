"""GARCH(1,1) volatility mechanics."""

import numpy as np
import pandas as pd

# Optional SciPy optimization. If missing, fall back gracefully.
try:
    from scipy.optimize import minimize
except Exception:
    minimize = None


# 3) GARCH(1,1) volatility for SPX (QMLE)
# =====================

def garch11_filter(r: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray: #Volatility output
    n = len(r)
    s2 = np.empty(n) #s2 = variance array
    if alpha + beta < 0.999:
        s2[0] = omega / max(1e-12, (1 - alpha - beta))
    else:
        s2[0] = np.var(r)
    for t in range(1, n):
        s2[t] = omega + alpha*(r[t-1]**2) + beta*s2[t-1]
        if not np.isfinite(s2[t]) or s2[t] <= 1e-18:
            s2[t] = max(1e-18, s2[t-1])
    return np.sqrt(s2)


def garch11_qml_fit(r: pd.Series):
    x = r.values.astype(float)
    x = x[np.isfinite(x)]
    if minimize is None or len(x) < 400:
        return 1e-6, 0.05, 0.94, 8.0  # fallback + nu

    # If SciPy is available (it is if minimize is), use gammaln for stable log-Gamma
    from scipy.special import gammaln

    def logpdf_std_t(z, nu):
        """
        Log-pdf of unit-variance Student-t (nu > 2).
        f(z)= Γ((ν+1)/2)/(Γ(ν/2)*sqrt((ν-2)π)) * (1+ z^2/(ν-2))^(-(ν+1)/2)
        """
        c = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log((nu - 2.0) * np.pi)
        return c - 0.5 * (nu + 1.0) * np.log1p((z * z) / (nu - 2.0))

    def nll(p):
        omega, a, b, nu = p
        # constraints
        if omega <= 0 or a < 0 or b < 0 or (a + b) >= 0.999 or nu <= 2.05:
            return 1e12

        sig = garch11_filter(x, omega, a, b) # sig = sigma
        z = x / sig

        lp = logpdf_std_t(z, nu)          # log f(z)
        # log f(x) = log f(z) - log(sig) so NLL must be log(sig) - log f(z)
        return float(np.sum(np.log(sig) - lp))

    v = float(np.var(x))
    p0 = np.array([0.05 * v, 0.06, 0.92, 8.0])  # inital guess: start nu ~ 8 (common for equity returns)
    bounds = [
        (1e-12, 10 * v),   # omega
        (1e-6, 0.45),      # alpha
        (1e-6, 0.98),      # beta
        (2.05, 200.0),     # nu  (cap it so optimizer doesn't drift to "Gaussian" infinity)
    ]

    res = minimize(nll, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 250})
    if res.success:
        return tuple(map(float, res.x))
    return tuple(map(float, p0))


def fit_spx_garch(rets, strict_no_lookahead=True, calib_end=None):
    if len(rets) == 0:
        raise ValueError("rets is empty — check price alignment / CSV load / date intersection.")

    # --- Fit GARCH only on calibration window (NO LOOKAHEAD) ---
    spx_r = rets["SPX"].dropna()

    if strict_no_lookahead:
        spx_r_fit = spx_r.loc[:calib_end]
    else:
        spx_r_fit = spx_r

    omega, alpha, beta, nu = garch11_qml_fit(spx_r_fit)

    # --- Apply filter forward on full sample (filter itself is causal) ---
    sig_spx = pd.Series(
        garch11_filter(spx_r.values.astype(float), omega, alpha, beta),
        index=spx_r.index,
        name="sig_spx"
    )

    params = {"omega": omega, "alpha": alpha, "beta": beta, "nu": nu}
    return sig_spx, params
