"""Modeles de marche sous la probabilite risque-neutre, taux nul :

    dS_t = S_t Sigma_t dB_t,      B = rho W + sqrt(1 - rho^2) W_perp,

ou la volatilite Sigma est dirigee par W. Trois dynamiques, avec les
parametres d'Abi Jaber & Gerard (2025, section 4) :

* ``bs``       : Black-Scholes, Sigma constante (markovien, marche complet) ;
* ``heston``   : Heston (1993), Sigma = sqrt(V) (markovien en (S, V)) ;
* ``fbergomi`` : Bergomi fractionnaire decale (non markovien) :
      Sigma_t = sqrt(f0) exp( (vov/2) X_t - (vov^2/4) Var(X_t) ),
      X_t = int_0^t (eps + t - s)^(H - 1/2) dW_s.

Chaque simulateur renvoie les trajectoires observees sur la grille de
couverture t_j = j T / J : le prix S et la volatilite instantanee Sigma.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MarketPaths:
    """Trajectoires observees sur la grille de couverture."""

    t: np.ndarray    # (J + 1,)
    S: np.ndarray    # (N, J + 1)
    vol: np.ndarray  # (N, J + 1), volatilite instantanee Sigma

    @property
    def n_paths(self):
        return self.S.shape[0]

    @property
    def n_steps(self):
        return self.S.shape[1] - 1

    @property
    def T(self):
        return float(self.t[-1])


def simulate_black_scholes(n_paths, n_steps, T, sigma=0.25, s0=1.0, seed=None):
    """Brownien geometrique sans derive (schema exact)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_inc = -0.5 * sigma**2 * dt + sigma * np.sqrt(dt) * z
    log_s = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1)
    t = np.linspace(0.0, T, n_steps + 1)
    return MarketPaths(t, s0 * np.exp(log_s), np.full((n_paths, n_steps + 1), sigma))


def simulate_heston(
    n_paths, n_steps, T, kappa=4.0, theta=0.0625, eta=0.7, rho=-0.7,
    v0=None, s0=1.0, n_sub=10, seed=None,
):
    """Heston : dV = kappa (theta - V) dt + eta sqrt(V) dW,  Sigma = sqrt(V).

    Schema d'Euler a troncature complete sur une grille ``n_sub`` fois plus
    fine que la grille de couverture, log-Euler pour S.
    """
    rng = np.random.default_rng(seed)
    v = np.full(n_paths, theta if v0 is None else v0, dtype=float)
    log_s = np.zeros(n_paths)
    h = T / (n_steps * n_sub)
    sqrt_h, rho_perp = np.sqrt(h), np.sqrt(1.0 - rho**2)
    S = np.empty((n_paths, n_steps + 1))
    vol = np.empty((n_paths, n_steps + 1))
    S[:, 0], vol[:, 0] = s0, np.sqrt(v)
    for j in range(1, n_steps + 1):
        for _ in range(n_sub):
            z_w = rng.standard_normal(n_paths)
            z_b = rho * z_w + rho_perp * rng.standard_normal(n_paths)
            v_pos = np.maximum(v, 0.0)
            sig = np.sqrt(v_pos)
            log_s += -0.5 * v_pos * h + sig * sqrt_h * z_b
            v += kappa * (theta - v_pos) * h + eta * sig * sqrt_h * z_w
        S[:, j] = s0 * np.exp(log_s)
        vol[:, j] = np.sqrt(np.maximum(v, 0.0))
    return MarketPaths(np.linspace(0.0, T, n_steps + 1), S, vol)


def simulate_shifted_fbergomi(
    n_paths, n_steps, T, f0=0.0625, vol_of_vol=1.6, hurst=0.1, eps=1.0 / 52,
    rho=-0.7, s0=1.0, n_sub=4, seed=None, chunk=5000,
):
    """Bergomi fractionnaire decale (noyau (eps + t)^(H - 1/2), non singulier).

    Le processus de Volterra X est discretise par une somme de Riemann dont
    les poids reproduisent exactement la variance de chaque increment :
    Var(X_t) = ((eps + t)^(2H) - eps^(2H)) / (2H) est donc exacte sur la grille,
    et E[Sigma_t^2] = f0 pour tout t.
    """
    rng = np.random.default_rng(seed)
    n_fine = n_steps * n_sub
    h = T / n_fine
    k = np.arange(1, n_fine + 1)
    # w_k^2 h = int_{(k-1)h}^{kh} (eps + u)^(2H - 1) du
    w = np.sqrt(
        ((eps + k * h) ** (2 * hurst) - (eps + (k - 1) * h) ** (2 * hurst))
        / (2 * hurst * h)
    )
    # X_i = sum_{j < i} w_{i-j} dW_j   pour i = 0..n_fine
    lag = np.arange(n_fine + 1)[:, None] - np.arange(n_fine)[None, :]
    kernel = np.where(lag >= 1, w[np.clip(lag, 1, n_fine) - 1], 0.0)
    t_fine = np.linspace(0.0, T, n_fine + 1)
    var_x = ((eps + t_fine) ** (2 * hurst) - eps ** (2 * hurst)) / (2 * hurst)
    rho_perp = np.sqrt(1.0 - rho**2)

    S = np.empty((n_paths, n_steps + 1))
    vol = np.empty((n_paths, n_steps + 1))
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        d_w = np.sqrt(h) * rng.standard_normal((m, n_fine))
        d_b = rho * d_w + rho_perp * np.sqrt(h) * rng.standard_normal((m, n_fine))
        x = d_w @ kernel.T
        sig = np.sqrt(f0) * np.exp(0.5 * vol_of_vol * x - 0.25 * vol_of_vol**2 * var_x)
        log_inc = -0.5 * sig[:, :-1] ** 2 * h + sig[:, :-1] * d_b
        log_s = np.concatenate([np.zeros((m, 1)), np.cumsum(log_inc, axis=1)], axis=1)
        S[start : start + m] = s0 * np.exp(log_s[:, ::n_sub])
        vol[start : start + m] = sig[:, ::n_sub]
    return MarketPaths(np.linspace(0.0, T, n_steps + 1), S, vol)


# Maturites de l'article : 6 mois (Heston) et 1 mois (Bergomi fractionnaire).
MODELS = {
    "bs": {"simulate": simulate_black_scholes, "T": 0.5, "label": "Black-Scholes"},
    "heston": {"simulate": simulate_heston, "T": 0.5, "label": "Heston"},
    "fbergomi": {
        "simulate": simulate_shifted_fbergomi,
        "T": 1.0 / 12,
        "label": "Bergomi fractionnaire decale",
    },
}

# Volatilite de reference sqrt(f0) = sqrt(theta) commune aux trois modeles.
REFERENCE_VOL = 0.25


def simulate(model, n_paths, n_steps, seed=None, T=None, **params):
    """Simule ``model`` ('bs', 'heston' ou 'fbergomi') sur sa maturite par defaut."""
    spec = MODELS[model]
    return spec["simulate"](
        n_paths, n_steps, spec["T"] if T is None else T, seed=seed, **params
    )
