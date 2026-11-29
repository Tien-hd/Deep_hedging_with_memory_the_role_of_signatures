"""Strategies de couverture parametrees (architecture d'Abi Jaber & Gerard 2025).

Toutes prennent les variables x de forme (batch, J, Q) et renvoient les
positions alpha de forme (batch, J) ; la richesse initiale ``x0`` est un
parametre entraine. Le PnL terminal est

    x0 + sum_j alpha_j (S_{t_{j+1}} - S_{t_j}) - payoff.

* ``FeedForwardHedger`` : ``depth`` couches cachees tanh de largeur ``width``
  puis un neurone de sortie sigmoide. Avec l'etat markovien en entree c'est le
  reseau « vanille » (VNN), avec des signatures le reseau a signatures (SNN).
* ``LSTMHedger`` : ``depth`` couches LSTM de largeur ``width`` (RNN), memes
  entrees markoviennes que le VNN, lues sequentiellement.
* ``LinearSignatureHedger`` : alpha lineaire en la signature, ajuste par
  moindres carres (le PnL est lineaire en les coefficients).

La sortie sigmoide convient aux calls consideres, dont le ratio de couverture
vit dans [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class FeedForwardHedger(nn.Module):
    def __init__(self, n_features, width=10, depth=3, x0=0.0):
        super().__init__()
        layers, d_prev = [], n_features
        for _ in range(depth):
            layers += [nn.Linear(d_prev, width), nn.Tanh()]
            d_prev = width
        layers += [nn.Linear(d_prev, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)
        self.x0 = nn.Parameter(torch.tensor(float(x0)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTMHedger(nn.Module):
    def __init__(self, n_features, width=10, depth=3, x0=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, width, num_layers=depth, batch_first=True)
        self.head = nn.Linear(width, 1)
        self.x0 = nn.Parameter(torch.tensor(float(x0)))

    def forward(self, x):
        hidden, _ = self.lstm(x)  # etats caches initialises a zero
        return torch.sigmoid(self.head(hidden)).squeeze(-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pnl(model, x, d_s, payoff):
    """PnL terminal de la strategie ``model`` sur un lot de trajectoires."""
    return model.x0 + (model(x) * d_s).sum(dim=1) - payoff


class LinearSignatureHedger:
    """alpha_j = c + <l, x_j> ; (x0, c, l) par moindres carres regularises.

    Le PnL s'ecrit  x0 + c (S_T - S_0) + <l, F> - payoff  avec
    F = sum_j x_j (S_{t_{j+1}} - S_{t_j}) : regression lineaire du payoff sur
    (1, S_T - S_0, F). La penalisation ridge est choisie sur 20 % des
    trajectoires d'entrainement mises de cote.
    """

    RIDGE_GRID = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)

    def __init__(self):
        self.x0, self.intercept, self.coef, self.ridge = 0.0, 0.0, None, None

    @staticmethod
    def regressors(x, d_s):
        """(S_T - S_0, F) pour un bloc : x (n, J, Q), d_s (n, J) -> (n, Q + 1)."""
        x, d_s = np.asarray(x, dtype=np.float64), np.asarray(d_s, dtype=np.float64)
        return np.concatenate(
            [d_s.sum(axis=1, keepdims=True), np.einsum("njq,nj->nq", x, d_s)], axis=1
        )

    @staticmethod
    def _solve(g, y, ridge):
        mean, scale = g.mean(axis=0), g.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        z = (g - mean) / scale
        gram = z.T @ z / len(z) + ridge * np.eye(z.shape[1])
        beta = np.linalg.solve(gram, z.T @ (y - y.mean()) / len(z)) / scale
        return y.mean() - mean @ beta, beta

    def fit(self, g, payoff):
        """``g`` : regresseurs (n, Q + 1) de tout le jeu d'entrainement."""
        n_fit = int(0.8 * len(g))
        best = None
        for ridge in self.RIDGE_GRID:
            x0, beta = self._solve(g[:n_fit], payoff[:n_fit], ridge)
            mse = np.mean((x0 + g[n_fit:] @ beta - payoff[n_fit:]) ** 2)
            if best is None or mse < best[0]:
                best = (mse, ridge)
        self.ridge = best[1]
        self.x0, beta = self._solve(g, payoff, self.ridge)
        self.intercept, self.coef = beta[0], beta[1:]
        return self

    def alpha(self, x):
        return self.intercept + np.asarray(x, dtype=np.float64) @ self.coef
