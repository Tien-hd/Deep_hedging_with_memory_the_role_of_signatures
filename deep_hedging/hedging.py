"""Backtest de couverture en temps discret (notations des TP 1-2).

Portefeuille auto-finance du vendeur de l'option, qui recoit la prime V_0 :
    V_{t_{i+1}} = V_{t_i} + [r V_{t_i} - (r - q) delta_i S_{t_i}] dt
                  + delta_i (S_{t_{i+1}} - S_{t_i}),
et PnL terminal = V_T - g(S_T).
"""

from __future__ import annotations

import numpy as np


def delta_hedge_backtest(t_grid, paths, delta_fn, payoff_fn, v0, r=0.0, q=0.0):
    """Rejoue la strategie ``delta_fn`` le long de chaque trajectoire.

    Parameters
    ----------
    t_grid : (N+1,) grille de dates.
    paths : (M, N+1) trajectoires du sous-jacent.
    delta_fn : callable (t_i, S_i) -> delta_i, vectorise en S_i (shape (M,)).
    payoff_fn : callable paths -> g, shape (M,).
    v0 : richesse initiale (prime recue par le vendeur).
    r, q : taux d'interet et taux de dividende/repo.

    Returns
    -------
    dict avec ``pnl`` (M,), ``wealth`` (M, N+1) et ``deltas`` (M, N).
    """
    n_paths, n_dates = paths.shape
    n_steps = n_dates - 1
    wealth = np.empty((n_paths, n_dates))
    deltas = np.empty((n_paths, n_steps))
    wealth[:, 0] = v0
    for i in range(n_steps):
        dt = t_grid[i + 1] - t_grid[i]
        s_i = paths[:, i]
        delta_i = np.broadcast_to(
            np.asarray(delta_fn(t_grid[i], s_i), dtype=float), s_i.shape
        )
        deltas[:, i] = delta_i
        wealth[:, i + 1] = (
            wealth[:, i]
            + (r * wealth[:, i] - (r - q) * delta_i * s_i) * dt
            + delta_i * (paths[:, i + 1] - s_i)
        )
    pnl = wealth[:, -1] - payoff_fn(paths)
    return {"pnl": pnl, "wealth": wealth, "deltas": deltas}


def pnl_summary(pnl):
    """Statistiques standard du PnL terminal."""
    pnl = np.asarray(pnl)
    return {
        "mean": float(pnl.mean()),
        "std": float(pnl.std()),
        "q05": float(np.quantile(pnl, 0.05)),
        "q95": float(np.quantile(pnl, 0.95)),
    }
