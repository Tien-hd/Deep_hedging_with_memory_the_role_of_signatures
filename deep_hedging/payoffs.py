"""Payoffs, definis sur la trajectoire complete (n_paths, n_steps + 1).

Les payoffs europeens n'utilisent que la derniere colonne S_T ; l'interface
``payoff(paths)`` est volontairement path-dependent pour preparer la suite du
projet (asiatiques, lookback, ...).
"""

from __future__ import annotations

import numpy as np


def european_call(K):
    def payoff(paths):
        return np.maximum(paths[..., -1] - K, 0.0)

    payoff.name = f"call(K={K})"
    return payoff


def european_put(K):
    def payoff(paths):
        return np.maximum(K - paths[..., -1], 0.0)

    payoff.name = f"put(K={K})"
    return payoff


def asian_call(K):
    """Call asiatique (moyenne arithmetique) - pour la suite du projet."""

    def payoff(paths):
        return np.maximum(paths.mean(axis=-1) - K, 0.0)

    payoff.name = f"asian_call(K={K})"
    return payoff


def lookback_put():
    """Put lookback flottant max(S) - S_T - pour la suite du projet."""

    def payoff(paths):
        return paths.max(axis=-1) - paths[..., -1]

    payoff.name = "lookback_put"
    return payoff


def trapezoid_weights(n_dates):
    """Poids de la regle des trapezes pour (1/T) int_0^T f(t) dt sur grille uniforme."""
    n = n_dates - 1
    w = np.full(n_dates, 1.0 / n)
    w[0] = w[-1] = 0.5 / n
    return w


def geometric_asian_call(K):
    """Call asiatique geometrique  (exp[(1/T) int_0^T log S_t dt] - K)^+ .

    L'integrale est discretisee par la regle des trapezes sur la grille.
    """

    def payoff(paths):
        w = trapezoid_weights(paths.shape[-1])
        return np.maximum(np.exp(np.log(paths) @ w) - K, 0.0)

    payoff.name = f"geometric_asian_call(K={K})"
    return payoff


def lookback_call():
    """Call lookback a strike flottant  S_T - min_{t <= T} S_t  (minimum sur la grille)."""

    def payoff(paths):
        return paths[..., -1] - paths.min(axis=-1)

    payoff.name = "lookback_call"
    return payoff


# Les trois payoffs d'Abi Jaber & Gerard (2025), section 4, avec S_0 = K = 1.
PAYOFFS = {
    "european": {"make": lambda: european_call(1.0), "label": "Call europeen"},
    "asian": {"make": lambda: geometric_asian_call(1.0), "label": "Call asiatique geometrique"},
    "lookback": {"make": lookback_call, "label": "Call lookback (strike flottant)"},
}
