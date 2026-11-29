"""Entrainement d'une strategie de couverture quadratique (algorithme 1 de
l'annexe A d'Abi Jaber & Gerard 2025) :

    min_theta  (1/I) sum_i ( x0 + sum_j alpha_theta(X^i_{t_j}) dS^i_{t_{j+1}} - xi^i )^2.

Hyperparametres par defaut de l'article : lots de 64 trajectoires, 64 epoques,
AdamW (weight decay 0.01), pas d'apprentissage en cosinus de 1e-2 a 1e-3.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .hedgers import pnl


@dataclass
class TrainConfig:
    epochs: int = 64
    batch_size: int = 64
    lr_max: float = 1e-2
    lr_min: float = 1e-3
    weight_decay: float = 0.01
    seed: int = 0
    n_evals: int = 30  # points de suivi, repartis geometriquement


def train_hedger(model, feats, d_s, payoff, cfg, eval_fn=None):
    """Entraine ``model`` en place.

    feats : (I, J, Q), d_s : (I, J), payoff : (I,). ``eval_fn(model)`` renvoie
    une erreur hors echantillon ; elle est appelee a ``n_evals`` etapes sans
    etre comptee dans le temps d'entrainement.

    Renvoie un dict : ``step``, ``time`` (secondes d'entrainement cumulees),
    ``eval`` (valeurs de eval_fn), ``train_time``, ``total_steps``.
    """
    n = feats.shape[0]
    steps_per_epoch = math.ceil(n / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch

    # La richesse initiale n'est pas penalisee.
    weights = [p for name, p in model.named_parameters() if name != "x0"]
    optimizer = torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": cfg.weight_decay},
            {"params": [model.x0], "weight_decay": 0.0},
        ],
        lr=cfg.lr_max,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=cfg.lr_min
    )
    eval_steps = set(np.unique(np.geomspace(10, total_steps, cfg.n_evals).astype(int)))
    eval_steps.add(total_steps)
    generator = torch.Generator().manual_seed(cfg.seed)
    history = {"step": [], "time": [], "eval": []}

    def record(step, elapsed):
        if eval_fn is not None:
            history["step"].append(int(step))
            history["time"].append(float(elapsed))
            history["eval"].append(float(eval_fn(model)))

    record(0, 0.0)
    train_time, step = 0.0, 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, generator=generator)
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size].sort().values
            start = time.perf_counter()
            loss = pnl(model, feats[idx], d_s[idx], payoff[idx]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_time += time.perf_counter() - start
            step += 1
            if step in eval_steps:
                record(step, train_time)
    history["train_time"] = train_time
    history["total_steps"] = total_steps
    return history
