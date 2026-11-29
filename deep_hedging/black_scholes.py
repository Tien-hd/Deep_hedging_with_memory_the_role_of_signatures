"""Formules fermees de Black-Scholes : prix, delta, gamma.

Conventions du cours (TP 1-2) :
    dS_t = mu S_t dt + sigma S_t dW_t  sous P^hist,
    taux d'interet r, taux de dividende/repo continu q.
Le prix du call s'ecrit  P(t,S) = S e^{-q tau} N(d1) - K e^{-r tau} N(d2),
avec tau = T - t le temps restant.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, tau, r, sigma, q):
    sqrt_tau = np.sqrt(tau)
    fwd = S * np.exp((r - q) * tau)
    d1 = np.log(fwd / K) / (sigma * sqrt_tau) + 0.5 * sigma * sqrt_tau
    d2 = d1 - sigma * sqrt_tau
    return d1, d2


def bs_price(S, K, tau, r=0.0, sigma=0.2, q=0.0, kind="call"):
    """Prix Black-Scholes d'un call/put europeen, vectorise en S et tau.

    ``tau`` est le temps restant T - t ; en tau = 0 on renvoie le payoff.
    """
    S, tau = np.asarray(S, dtype=float), np.asarray(tau, dtype=float)
    S, tau = np.broadcast_arrays(S, tau)
    out = np.empty_like(S)
    expired = tau <= 0.0
    if kind == "call":
        out[expired] = np.maximum(S[expired] - K, 0.0)
    elif kind == "put":
        out[expired] = np.maximum(K - S[expired], 0.0)
    else:
        raise ValueError(f"kind inconnu : {kind!r}")
    alive = ~expired
    if np.any(alive):
        d1, d2 = _d1_d2(S[alive], K, tau[alive], r, sigma, q)
        disc_r = np.exp(-r * tau[alive])
        disc_q = np.exp(-q * tau[alive])
        call = S[alive] * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
        if kind == "call":
            out[alive] = call
        else:  # parite call-put
            out[alive] = call - S[alive] * disc_q + K * disc_r
    return out


def bs_delta(S, K, tau, r=0.0, sigma=0.2, q=0.0, kind="call"):
    """Delta Black-Scholes  dP/dS = e^{-q tau} N(d1)  (call)."""
    S, tau = np.asarray(S, dtype=float), np.asarray(tau, dtype=float)
    S, tau = np.broadcast_arrays(S, tau)
    out = np.empty_like(S)
    expired = tau <= 0.0
    if kind == "call":
        out[expired] = (S[expired] > K).astype(float)
    elif kind == "put":
        out[expired] = -(S[expired] < K).astype(float)
    else:
        raise ValueError(f"kind inconnu : {kind!r}")
    alive = ~expired
    if np.any(alive):
        d1, _ = _d1_d2(S[alive], K, tau[alive], r, sigma, q)
        disc_q = np.exp(-q * tau[alive])
        if kind == "call":
            out[alive] = disc_q * norm.cdf(d1)
        else:
            out[alive] = -disc_q * norm.cdf(-d1)
    return out


def bs_gamma(S, K, tau, r=0.0, sigma=0.2, q=0.0):
    """Gamma Black-Scholes (identique pour call et put)."""
    S, tau = np.asarray(S, dtype=float), np.asarray(tau, dtype=float)
    S, tau = np.broadcast_arrays(S, tau)
    out = np.zeros_like(S)
    alive = tau > 0.0
    if np.any(alive):
        d1, _ = _d1_d2(S[alive], K, tau[alive], r, sigma, q)
        disc_q = np.exp(-q * tau[alive])
        out[alive] = disc_q * norm.pdf(d1) / (S[alive] * sigma * np.sqrt(tau[alive]))
    return out
