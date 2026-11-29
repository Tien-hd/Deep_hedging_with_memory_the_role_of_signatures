"""Signatures tronquees de trajectoires lineaires par morceaux (PyTorch).

Pour un chemin X : [0, t] -> R^d, la signature tronquee a l'ordre M est la
collection des integrales iterees

    Sig^(k)(X) = int_{0 < u_1 < ... < u_k < t} dX_{u_1} (x) ... (x) dX_{u_k},   k = 1..M,

rangees par niveau : d + d^2 + ... + d^M coordonnees. La coordonnee associee
au mot (i_1, ..., i_k) est a l'indice sum_m i_m d^(k-m) du niveau k.

Calcul : la signature d'un segment d'increment D est exp(D) = (D, D(x)D/2!, ...)
et la relation de Chen donne Sig(X * Y) = Sig(X) (x) Sig(Y). On met donc a jour
la signature courante a chaque pas de temps, ce qui fournit en une passe la
signature du chemin arrete a chaque date (``signature_stream``).
"""

from __future__ import annotations

import itertools

import torch


def signature_dim(d, depth):
    """Nombre de coordonnees des niveaux 1..depth pour un chemin de dimension d."""
    return sum(d**k for k in range(1, depth + 1))


def signature_words(d, depth):
    """Mots (i_1, ..., i_k) dans l'ordre des coordonnees renvoyees."""
    return [
        word
        for k in range(1, depth + 1)
        for word in itertools.product(range(d), repeat=k)
    ]


def _chen_update(levels, dx):
    """Remplace ``levels`` (Sig du chemin) par Sig du chemin prolonge de dx.

    Schema de Horner : le niveau k devient
        S_k + (S_{k-1} + (... (S_1 + dx/k) (x) dx/(k-1) ...) (x) dx/2) (x) dx.
    """
    batch, depth = dx.shape[0], len(levels)
    for k in range(depth, 0, -1):
        acc = dx / k
        for i in range(1, k):
            acc = ((levels[i - 1] + acc).unsqueeze(2) * (dx / (k - i)).unsqueeze(1)).reshape(
                batch, -1
            )
        levels[k - 1] = levels[k - 1] + acc
    return levels


def signature(path, depth):
    """Signature tronquee du chemin entier.

    path : (batch, L + 1, d)  ->  (batch, signature_dim(d, depth)).
    """
    batch, _, d = path.shape
    levels = [path.new_zeros(batch, d**k) for k in range(1, depth + 1)]
    increments = path[:, 1:] - path[:, :-1]
    for step in range(increments.shape[1]):
        levels = _chen_update(levels, increments[:, step])
    return torch.cat(levels, dim=1)


def signature_stream(path, depth):
    """Signature du chemin arrete a chaque date.

    path : (batch, L + 1, d)  ->  (batch, L + 1, signature_dim(d, depth)),
    la tranche [:, j] etant la signature de path[:, : j + 1] (nulle en j = 0).
    """
    batch, n_dates, d = path.shape
    out = path.new_zeros(batch, n_dates, signature_dim(d, depth))
    levels = [path.new_zeros(batch, d**k) for k in range(1, depth + 1)]
    increments = path[:, 1:] - path[:, :-1]
    for step in range(n_dates - 1):
        levels = _chen_update(levels, increments[:, step])
        out[:, step + 1] = torch.cat(levels, dim=1)
    return out
