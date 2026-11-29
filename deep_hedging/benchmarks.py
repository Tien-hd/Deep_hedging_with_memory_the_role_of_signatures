"""Strategies de reference (sans apprentissage), toutes a taux nul.

Chaque fonction renvoie ``(x0, alpha)`` : la richesse initiale et le nombre
de titres alpha[:, j] detenus sur [t_j, t_{j+1}], pour chaque trajectoire.
Le PnL terminal s'obtient avec ``hedge_pnl``.

* Black-Scholes : call europeen, call asiatique geometrique (forme fermee
  exacte pour la moyenne discretisee par trapezes), call lookback a strike
  flottant (formule en surveillance continue).
* Heston : couverture quadratique (variance minimale) du call europeen,
      alpha = dC/dS + rho eta / S * dC/dV,
  calculee par inversion de Fourier (methode COS de Fang & Oosterlee).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .black_scholes import bs_delta, bs_price
from .payoffs import trapezoid_weights


def hedge_pnl(x0, alpha, S, payoff):
    """PnL terminal  x0 + sum_j alpha_j (S_{j+1} - S_j) - payoff."""
    return x0 + np.sum(alpha * np.diff(S, axis=1), axis=1) - payoff


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------

def bs_european_call(t, S, K, sigma):
    tau = (t[-1] - t[:-1])[None, :]
    alpha = bs_delta(S[:, :-1], K, tau, sigma=sigma)
    x0 = float(bs_price(S[0, 0], K, t[-1], sigma=sigma))
    return x0, alpha


def bs_geometric_asian_call(t, S, K, sigma):
    """Call sur G = exp(sum_k w_k log S_k), poids w des trapezes.

    Conditionnellement a F_{t_i}, log G est gaussien de moyenne mu_i et de
    variance v_i ; le prix vaut e^{mu + v/2} N(d1) - K N(d2), et le delta est
    la sensibilite au cours via les dates futures : e^{mu + v/2} N(d1) F_i / S_i,
    ou F_i est la somme des poids des dates posterieures a t_i.
    """
    n_dates = S.shape[1]
    dt = t[1] - t[0]
    w = trapezoid_weights(n_dates)
    tail = np.cumsum(w[::-1])[::-1]              # R_l = sum_{k >= l} w_k
    # Sommes sur l = i+1..J de R_l et R_l^2, pour i = 0..J-1
    sum_tail = np.cumsum(tail[::-1])[::-1][1:]
    sum_tail_sq = np.cumsum((tail**2)[::-1])[::-1][1:]
    future_weight = tail[1:]                      # F_i

    log_s = np.log(S[:, :-1])
    known = np.cumsum(log_s * w[:-1], axis=1)     # sum_{k <= i} w_k log S_k
    mu = known + future_weight * log_s - 0.5 * sigma**2 * dt * sum_tail
    v = sigma**2 * dt * sum_tail_sq
    sqrt_v = np.sqrt(v)
    d1 = (mu - np.log(K) + v) / sqrt_v
    forward = np.exp(mu + 0.5 * v)
    alpha = forward * norm.cdf(d1) * future_weight / S[:, :-1]
    x0 = float(forward[0, 0] * norm.cdf(d1[0, 0]) - K * norm.cdf(d1[0, 0] - sqrt_v[0]))
    return x0, alpha


def bs_lookback_call(t, S, sigma):
    """Call lookback S_T - min S en surveillance continue (taux nul) :

        C = S N(a1) - m N(a2) + S s [n(a1) + a1 (N(a1) - 1)],   s = sigma sqrt(tau),
        a1 = (ln(S/m) + s^2/2) / s,   a2 = a1 - s,
        dC/dS = 2 N(a1) - 1 + s [n(a1) + a1 (N(a1) - 1)].

    Reference « naive » : le minimum du payoff est pris sur la grille.
    """
    s = sigma * np.sqrt(t[-1] - t[:-1])[None, :]
    running_min = np.minimum.accumulate(S, axis=1)[:, :-1]
    a1 = (np.log(S[:, :-1] / running_min) + 0.5 * s**2) / s
    bracket = norm.pdf(a1) + a1 * (norm.cdf(a1) - 1.0)
    alpha = 2.0 * norm.cdf(a1) - 1.0 + s * bracket
    s0, a0, b0 = s[0, 0], a1[0, 0], bracket[0, 0]
    x0 = float(S[0, 0] * (norm.cdf(a0) - norm.cdf(a0 - s0) + s0 * b0))
    return x0, alpha


# ---------------------------------------------------------------------------
# Heston : call europeen par la methode COS
# ---------------------------------------------------------------------------

def _heston_log_cf(u, tau, v, kappa, theta, eta, rho):
    """Renvoie (psi, D) avec E[exp(i u ln(S_T/S_t))] = exp(psi), psi = C + D v."""
    iu = 1j * u
    beta = kappa - rho * eta * iu
    d = np.sqrt(beta**2 + eta**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    big_d = (beta - d) / eta**2 * (1.0 - e) / (1.0 - g * e)
    big_c = kappa * theta / eta**2 * ((beta - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    return big_c + big_d * v, big_d


def heston_call_cos(S, v, tau, K, kappa, theta, eta, rho, n_cos=256, width=14.0):
    """Prix, dC/dS et dC/dV du call europeen dans Heston (taux nul).

    ``S``, ``v``, ``tau`` : tableaux 1D de meme taille (un etat par entree).
    On calcule le put par serie de Fourier-cosinus sur [a, b] centre sur la
    loi de ln(S_T/K), puis le call par parite.
    """
    S, v, tau = (np.asarray(a, dtype=float)[:, None] for a in (S, v, tau))
    x = np.log(S / K)
    # Cumulants c1, c2 de ln(S_T/S_t) par differences finies de psi en 0
    h = 1e-3
    psi_p, _ = _heston_log_cf(h, tau, v, kappa, theta, eta, rho)
    psi_m, _ = _heston_log_cf(-h, tau, v, kappa, theta, eta, rho)
    c1 = ((psi_p - psi_m) / (2j * h)).real
    c2 = np.maximum((-(psi_p + psi_m) / h**2).real, 1e-12)
    half = width * np.sqrt(c2)
    a, b = x + c1 - half, x + c1 + half

    k = np.arange(n_cos)[None, :]
    u = k * np.pi / (b - a)
    psi, big_d = _heston_log_cf(u, tau, v, kappa, theta, eta, rho)
    phase = np.exp(psi + 1j * u * (x - a))

    # Coefficients du put K (1 - e^y)^+ integre sur [a, c], c = min(0, b)
    c = np.minimum(0.0, b)
    arg = u * (c - a)
    chi = (np.cos(arg) * np.exp(c) - np.exp(a) + u * np.sin(arg) * np.exp(c)) / (1.0 + u**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi_k = np.where(k == 0, c - a, np.sin(arg) / u)
    coef = 2.0 / (b - a) * (psi_k - chi)
    coef = np.where(a < 0.0, coef, 0.0)           # put sans valeur si a >= 0
    coef[:, 0] *= 0.5

    put = K * np.sum((phase * coef).real, axis=1)
    dput_dx = K * np.sum((phase * 1j * u * coef).real, axis=1)
    dput_dv = K * np.sum((phase * big_d * coef).real, axis=1)
    S, x = S[:, 0], x[:, 0]
    price = put + S - K
    delta = 1.0 + dput_dx / S
    return price, delta, dput_dv


def heston_european_call(
    t, S, vol, K, kappa=4.0, theta=0.0625, eta=0.7, rho=-0.7, chunk=8000
):
    """Couverture de variance minimale du call europeen dans Heston."""
    n_paths, n_steps = S.shape[0], S.shape[1] - 1
    s_flat = S[:, :-1].reshape(-1)
    v_flat = (vol[:, :-1] ** 2).reshape(-1)
    tau_flat = np.broadcast_to(t[-1] - t[:-1], (n_paths, n_steps)).reshape(-1)
    alpha = np.empty_like(s_flat)
    for start in range(0, s_flat.size, chunk):
        sl = slice(start, start + chunk)
        _, delta, vega = heston_call_cos(
            s_flat[sl], v_flat[sl], tau_flat[sl], K, kappa, theta, eta, rho
        )
        alpha[sl] = delta + rho * eta * vega / s_flat[sl]
    x0 = float(
        heston_call_cos(S[:1, 0], vol[:1, 0] ** 2, t[-1:], K, kappa, theta, eta, rho)[0][0]
    )
    return x0, np.clip(alpha.reshape(n_paths, n_steps), 0.0, 1.0)
