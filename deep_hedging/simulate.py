"""Simulation de trajectoires : generateur de donnees synthetiques du projet.

Schema exact pour le brownien geometrique :
    S_{t_{i+1}} = S_{t_i} exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z_{i+1}).
"""

from __future__ import annotations

import numpy as np


def simulate_gbm(n_paths, n_steps, T, s0, mu, sigma, rng=None):
    """Simule ``n_paths`` trajectoires GBM sur [0, T] avec ``n_steps`` pas.

    Returns
    -------
    t_grid : ndarray, shape (n_steps + 1,)
    paths  : ndarray, shape (n_paths, n_steps + 1), avec paths[:, 0] = s0.
    """
    rng = np.random.default_rng(rng)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    z = rng.standard_normal((n_paths, n_steps))
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_increments, axis=1)], axis=1
    )
    return t_grid, s0 * np.exp(log_paths)
