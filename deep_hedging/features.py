"""Jeux de donnees et variables d'entree des reseaux.

Les variables observees a la date t_j sont (t_j, S_{t_j}, Sigma_{t_j}) comme
dans Abi Jaber & Gerard (2025) ; dans Black-Scholes la volatilite est
constante et on observe seulement (t_j, S_{t_j}).

Les entrees des reseaux sont les signatures tronquees a l'ordre M du chemin
observe arrete en t_j, puis centrees-reduites :
* M = 1 : (t_j, S_{t_j} - S_0, Sigma_{t_j} - Sigma_0), c'est-a-dire l'etat
  markovien, utilise par le reseau feedforward « vanille » et par le LSTM ;
* M >= 2 : variables du reseau a signatures.

Les signatures sont calculees une fois pour toutes (« offline ») et stockees
sur disque en ``float32`` ; elles sont relues en memoire partagee (memmap),
ce qui permet de lancer plusieurs entrainements en parallele.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .models import REFERENCE_VOL, MarketPaths, simulate
from .signature import signature_dim, signature_stream

N_EVAL = 2000  # trajectoires de test utilisees pour suivre l'entrainement

# Normalisation des entrees :
#   "unit"   : chemin ramene a l'echelle unite, signature brute (les termes
#              d'ordre k decroissent naturellement comme 1/k!) ;
#   "raw"    : chemin (t, S, Sigma) non normalise, signature brute ;
#   "zscore" : chaque coordonnee de la signature est centree-reduite.
SCALINGS = ("unit", "raw", "zscore")
DEFAULT_SCALING = "unit"


def cache_dir():
    default = Path(__file__).resolve().parents[1] / "outputs" / "cache"
    path = Path(os.environ.get("DEEP_HEDGING_CACHE", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class DataSpec:
    model: str
    n_steps: int = 126
    n_train: int = 10_000
    n_test: int = 50_000
    seed_train: int = 1
    seed_test: int = 2
    scaling: str = DEFAULT_SCALING

    @property
    def key(self):
        return (
            f"{self.model}_J{self.n_steps}_tr{self.n_train}s{self.seed_train}"
            f"_te{self.n_test}s{self.seed_test}"
        )

    @property
    def feature_key(self):
        return f"{self.key}_{self.scaling}"

    @property
    def n_channels(self):
        return 2 if self.model == "bs" else 3


def load_paths(spec):
    """Trajectoires d'entrainement et de test (simulees une fois, puis relues)."""
    file = cache_dir() / f"paths_{spec.key}.npz"
    if not file.exists():
        train = simulate(spec.model, spec.n_train, spec.n_steps, seed=spec.seed_train)
        test = simulate(spec.model, spec.n_test, spec.n_steps, seed=spec.seed_test)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(
            tmp, t=train.t, S_train=train.S, vol_train=train.vol,
            S_test=test.S, vol_test=test.vol,
        )
        tmp.replace(file)
    data = np.load(file)
    return (
        MarketPaths(data["t"], data["S_train"], data["vol_train"]),
        MarketPaths(data["t"], data["S_test"], data["vol_test"]),
    )


def path_channels(paths, n_channels, scaling=DEFAULT_SCALING):
    """Chemin observe (t, S[, Sigma]), eventuellement ramene a l'echelle unite.

    La signature ne depend que des increments : seule l'echelle de chaque canal
    compte. A l'echelle unite, t/T parcourt [0, 1], le prix est divise par son
    ecart type terminal de reference S_0 sigma sqrt(T) et la volatilite par sigma.
    """
    n_paths, n_dates = paths.S.shape
    if scaling == "raw":
        scales = (1.0, 1.0, 1.0)
    else:
        scales = (paths.T, paths.S[0, 0] * REFERENCE_VOL * np.sqrt(paths.T), REFERENCE_VOL)
    channels = [np.broadcast_to(paths.t / scales[0], (n_paths, n_dates)), paths.S / scales[1]]
    if n_channels == 3:
        channels.append(paths.vol / scales[2])
    return np.stack(channels, axis=2)


def raw_signature_features(channels, order, out=None):
    """Signatures du chemin arrete en t_0..t_{J-1} : (N, J, Q) en float32."""
    n_paths, n_dates, d = channels.shape
    q = signature_dim(d, order)
    if out is None:
        out = np.empty((n_paths, n_dates - 1, q), dtype=np.float32)
    chunk = max(50, int(2e7 / (n_dates * q)))
    for start in range(0, n_paths, chunk):
        block = torch.from_numpy(channels[start : start + chunk])
        stream = signature_stream(block, order)[:, :-1]
        out[start : start + chunk] = stream.numpy().astype(np.float32)
    return out


def _feature_files(spec, order):
    stem = f"sig_{spec.feature_key}_M{order}"
    base = cache_dir()
    return base / f"{stem}_train.npy", base / f"{stem}_eval.npy", base / f"{stem}_stats.npz"


def prepare_features(spec, order):
    """Calcule et met en cache les variables centrees-reduites (idempotent)."""
    train_file, eval_file, stats_file = _feature_files(spec, order)
    if train_file.exists() and eval_file.exists() and stats_file.exists():
        return
    train, test = load_paths(spec)
    q = signature_dim(spec.n_channels, order)
    shape = (spec.n_train, spec.n_steps, q)
    tmp = train_file.with_suffix(".tmp.npy")
    feats = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
    raw_signature_features(path_channels(train, spec.n_channels, spec.scaling), order, out=feats)

    mean32, std32 = np.zeros(q, dtype=np.float32), np.ones(q, dtype=np.float32)
    if spec.scaling == "zscore":
        # Moyenne et ecart type par coordonnee, sur toutes les trajectoires et dates
        total, total_sq, block = np.zeros(q), np.zeros(q), 500
        for start in range(0, spec.n_train, block):
            x = feats[start : start + block].astype(np.float64).reshape(-1, q)
            total += x.sum(axis=0)
            total_sq += (x**2).sum(axis=0)
        count = spec.n_train * spec.n_steps
        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
        std = np.where(std > 1e-12, std, 1.0)
        mean32, std32 = mean.astype(np.float32), std.astype(np.float32)
        for start in range(0, spec.n_train, block):
            feats[start : start + block] = (feats[start : start + block] - mean32) / std32
    feats.flush()
    del feats

    eval_paths = MarketPaths(test.t, test.S[:N_EVAL], test.vol[:N_EVAL])
    eval_feats = raw_signature_features(
        path_channels(eval_paths, spec.n_channels, spec.scaling), order
    )
    np.save(eval_file, (eval_feats - mean32) / std32)
    np.savez(stats_file, mean=mean32, std=std32)
    tmp.replace(train_file)


def load_features(spec, order):
    """Renvoie (train, eval, mean, std) ; train et eval sont des tenseurs memmap."""
    prepare_features(spec, order)
    train_file, eval_file, stats_file = _feature_files(spec, order)
    stats = np.load(stats_file)
    train = torch.from_numpy(np.load(train_file, mmap_mode="c"))
    evaluation = torch.from_numpy(np.load(eval_file, mmap_mode="c"))
    return train, evaluation, stats["mean"], stats["std"]


def iter_test_features(spec, order, test, mean, std, chunk=2000):
    """Parcourt le jeu de test par blocs : (tranche, variables centrees-reduites)."""
    for start in range(0, test.n_paths, chunk):
        sl = slice(start, start + chunk)
        block = MarketPaths(test.t, test.S[sl], test.vol[sl])
        raw = raw_signature_features(path_channels(block, spec.n_channels, spec.scaling), order)
        yield sl, torch.from_numpy((raw - mean) / std)
