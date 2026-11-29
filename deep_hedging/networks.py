"""Reseaux feedforward (notation de la seance 4 : F_theta = sigma_L o A_L o ...).

Un seul reseau, partage entre les dates, prend en entree l'etat normalise
(T - t_i, ln(S_{t_i}/K)) et renvoie delta_i. Pour un call sans frictions le
delta vit dans [0, 1] : ``output="sigmoid"`` impose cette contrainte.
"""

from __future__ import annotations

import torch
from torch import nn


class FeedForwardNet(nn.Module):
    """MLP  F_theta : R^d_in -> R^d_out."""

    def __init__(
        self,
        d_in=2,
        d_out=1,
        hidden=(32, 32),
        activation=nn.ReLU,
        output="linear",
    ):
        super().__init__()
        layers, d_prev = [], d_in
        for width in hidden:
            layers += [nn.Linear(d_prev, width), activation()]
            d_prev = width
        layers.append(nn.Linear(d_prev, d_out))
        if output == "sigmoid":
            layers.append(nn.Sigmoid())
        elif output != "linear":
            raise ValueError(f"output inconnu : {output!r}")
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def make_features(tau, s, K):
    """Entrees normalisees du reseau : (temps restant, log-moneyness).

    ``tau`` et ``s`` sont des tenseurs de meme forme (ou broadcastables).
    """
    tau, s = torch.broadcast_tensors(tau, s)
    return torch.stack([tau, torch.log(s / K)], dim=-1)
