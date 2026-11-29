"""Experiences numeriques : configuration, execution et suites.

Une experience = un modele, un payoff, une strategie (et une graine). Son
resultat est ecrit dans ``outputs/runs/<nom>.json`` (metriques, courbe
d'apprentissage) et ``<nom>.npz`` (PnL hors echantillon, quelques positions).
Les suites reprennent le plan d'Abi Jaber & Gerard (2025) :

* ``main``   : VNN / SNN / RNN et references, 3 modeles x 3 payoffs ;
* ``orders`` : effet de l'ordre de troncature de la signature ;
* ``archi``  : effet de la largeur et de la profondeur des reseaux.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import benchmarks
from .features import (
    DEFAULT_SCALING,
    N_EVAL,
    DataSpec,
    iter_test_features,
    load_features,
    load_paths,
)
from .hedgers import (
    FeedForwardHedger,
    LinearSignatureHedger,
    LSTMHedger,
    count_parameters,
    pnl,
)
from .models import REFERENCE_VOL
from .payoffs import PAYOFFS
from .trainer import TrainConfig, train_hedger

N_SAMPLE_PATHS = 4       # trajectoires de test dont on conserve les positions
MAIN_ORDER = 4           # ordre de troncature de l'article pour le SNN
MAX_ORDER = {"bs": 6, "heston": 5, "fbergomi": 5}
NETWORKS = ("vnn", "snn", "rnn")


def results_dir():
    default = Path(__file__).resolve().parents[1] / "outputs" / "runs"
    path = Path(os.environ.get("DEEP_HEDGING_RUNS", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class ExpConfig:
    model: str            # bs | heston | fbergomi
    payoff: str           # european | asian | lookback
    hedger: str           # vnn | snn | rnn | siglin | bs | fourier
    sig_order: int = 1    # utilise par snn et siglin
    width: int = 10
    depth: int = 3
    seed: int = 0
    epochs: int = 64
    batch_size: int = 64
    scaling: str = DEFAULT_SCALING   # normalisation des entrees (cf. features.py)

    @property
    def order(self):
        return self.sig_order if self.hedger in ("snn", "siglin") else 1

    @property
    def name(self):
        parts = [self.model, self.payoff, self.hedger]
        if self.hedger in ("snn", "siglin"):
            parts.append(f"M{self.sig_order}")
        if self.hedger in NETWORKS:
            parts += [f"w{self.width}", f"d{self.depth}", f"s{self.seed}"]
            if self.epochs != 64:
                parts.append(f"e{self.epochs}")
        if self.scaling != DEFAULT_SCALING and self.hedger in NETWORKS + ("siglin",):
            parts.append(self.scaling)
        return "-".join(parts)


def _benchmark(cfg, paths):
    if cfg.hedger == "fourier":
        if (cfg.model, cfg.payoff) != ("heston", "european"):
            raise ValueError("reference de Fourier : call europeen dans Heston seulement")
        return benchmarks.heston_european_call(paths.t, paths.S, paths.vol, 1.0)
    if cfg.payoff == "european":
        return benchmarks.bs_european_call(paths.t, paths.S, 1.0, REFERENCE_VOL)
    if cfg.payoff == "asian":
        return benchmarks.bs_geometric_asian_call(paths.t, paths.S, 1.0, REFERENCE_VOL)
    return benchmarks.bs_lookback_call(paths.t, paths.S, REFERENCE_VOL)


def run_experiment(cfg, force=False):
    """Execute l'experience (ou relit son resultat s'il existe deja)."""
    out = results_dir()
    json_file = out / f"{cfg.name}.json"
    if json_file.exists() and not force:
        return json.loads(json_file.read_text())

    torch.set_num_threads(1)
    wall_start = time.perf_counter()
    spec = DataSpec(cfg.model, scaling=cfg.scaling)
    train, test = load_paths(spec)
    payoff_fn = PAYOFFS[cfg.payoff]["make"]()
    xi_train, xi_test = payoff_fn(train.S), payoff_fn(test.S)
    d_s_test = np.diff(test.S, axis=1)
    result = {"name": cfg.name, "config": asdict(cfg)}

    if cfg.hedger in ("bs", "fourier"):
        x0, alpha = _benchmark(cfg, test)
        pnl_test = benchmarks.hedge_pnl(x0, alpha, test.S, xi_test)
        alpha_samples = alpha[:N_SAMPLE_PATHS]

    elif cfg.hedger == "siglin":
        feats, _, mean, std = load_features(spec, cfg.order)
        d_s_train = np.diff(train.S, axis=1)
        start = time.perf_counter()
        regressors = np.concatenate(
            [
                LinearSignatureHedger.regressors(feats[i : i + 500], d_s_train[i : i + 500])
                for i in range(0, spec.n_train, 500)
            ]
        )
        hedger = LinearSignatureHedger().fit(regressors, xi_train)
        result.update(
            train_time=time.perf_counter() - start,
            n_features=int(feats.shape[2]),
            n_params=int(feats.shape[2]) + 2,
            ridge=hedger.ridge,
            train_mse=float(np.mean((hedger.x0 + regressors @ np.r_[hedger.intercept, hedger.coef] - xi_train) ** 2)),
        )
        x0 = hedger.x0
        pnl_test = np.empty(spec.n_test)
        for sl, x in iter_test_features(spec, cfg.order, test, mean, std):
            alpha = hedger.alpha(x.numpy())
            if sl.start == 0:
                alpha_samples = alpha[:N_SAMPLE_PATHS]
            pnl_test[sl] = x0 + (alpha * d_s_test[sl]).sum(axis=1) - xi_test[sl]

    elif cfg.hedger in NETWORKS:
        feats, feats_eval, mean, std = load_features(spec, cfg.order)
        as_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        d_s, xi = as_tensor(np.diff(train.S, axis=1)), as_tensor(xi_train)
        d_s_eval, xi_eval = as_tensor(d_s_test[:N_EVAL]), as_tensor(xi_test[:N_EVAL])
        feats_eval = feats_eval.clone()

        torch.manual_seed(cfg.seed)
        cls = LSTMHedger if cfg.hedger == "rnn" else FeedForwardHedger
        model = cls(feats.shape[2], cfg.width, cfg.depth, x0=float(xi_train.mean()))

        def eval_fn(m):
            with torch.no_grad():
                return pnl(m, feats_eval, d_s_eval, xi_eval).pow(2).mean().item()

        train_cfg = TrainConfig(epochs=cfg.epochs, batch_size=cfg.batch_size, seed=cfg.seed)
        history = train_hedger(model, feats, d_s, xi, train_cfg, eval_fn)

        x0 = model.x0.item()
        pnl_test = np.empty(spec.n_test)
        with torch.no_grad():
            for sl, x in iter_test_features(spec, cfg.order, test, mean, std):
                alpha = model(x).numpy().astype(np.float64)
                if sl.start == 0:
                    alpha_samples = alpha[:N_SAMPLE_PATHS]
                pnl_test[sl] = x0 + (alpha * d_s_test[sl]).sum(axis=1) - xi_test[sl]
            # Erreur en echantillon, sur toutes les trajectoires d'entrainement
            train_sq = 0.0
            for i in range(0, spec.n_train, N_EVAL):
                sl = slice(i, i + N_EVAL)
                train_sq += pnl(model, feats[sl], d_s[sl], xi[sl]).pow(2).sum().item()
            train_mse = train_sq / spec.n_train
        torch.save(model.state_dict(), out / f"{cfg.name}.pt")
        result.update(
            n_features=int(feats.shape[2]),
            n_params=count_parameters(model),
            train_mse=train_mse,
            train_time=history["train_time"],
            total_steps=history["total_steps"],
            time_per_step=history["train_time"] / history["total_steps"],
            history={k: history[k] for k in ("step", "time", "eval")},
        )
    else:
        raise ValueError(f"strategie inconnue : {cfg.hedger!r}")

    squared = pnl_test**2
    result.update(
        mse=float(squared.mean()),
        mse_se=float(squared.std() / np.sqrt(len(squared))),
        mean_pnl=float(pnl_test.mean()),
        x0=float(x0),
        mean_payoff=float(xi_test.mean()),
        wall=time.perf_counter() - wall_start,
    )
    np.savez(
        out / f"{cfg.name}.npz",
        pnl=pnl_test.astype(np.float32),
        alpha=np.asarray(alpha_samples, dtype=np.float32),
        S=test.S[:N_SAMPLE_PATHS].astype(np.float32),
        t=test.t,
    )
    json_file.write_text(json.dumps(result, indent=1))
    return result


# ---------------------------------------------------------------------------
# Suites d'experiences
# ---------------------------------------------------------------------------

def suite_main(seeds_fnn=3, seeds_rnn=2):
    configs = []
    for model in ("bs", "heston", "fbergomi"):
        for payoff in ("european", "asian", "lookback"):
            configs.append(ExpConfig(model, payoff, "bs"))
            if (model, payoff) == ("heston", "european"):
                configs.append(ExpConfig(model, payoff, "fourier"))
            for seed in range(seeds_fnn):
                configs.append(ExpConfig(model, payoff, "vnn", seed=seed))
                configs.append(ExpConfig(model, payoff, "snn", sig_order=MAIN_ORDER, seed=seed))
            for seed in range(seeds_rnn):
                configs.append(ExpConfig(model, payoff, "rnn", seed=seed))
    return configs


def suite_orders(seeds=5, seeds_top=3):
    configs = []
    for model in ("bs", "heston", "fbergomi"):
        for payoff in ("asian", "lookback"):
            for order in range(1, MAX_ORDER[model] + 1):
                n_seeds = seeds_top if order == MAX_ORDER[model] else seeds
                for seed in range(n_seeds):
                    if order == 1:  # la signature d'ordre 1 est l'etat markovien : VNN
                        configs.append(ExpConfig(model, payoff, "vnn", seed=seed))
                    else:
                        configs.append(ExpConfig(model, payoff, "snn", sig_order=order, seed=seed))
                configs.append(ExpConfig(model, payoff, "siglin", sig_order=order))
    return configs


def suite_archi(seeds=3):
    configs = []
    shapes = [(5, 3), (10, 3), (20, 3), (40, 3), (10, 1), (10, 2), (10, 4)]
    for payoff in ("asian", "lookback"):
        for width, depth in shapes:
            for seed in range(seeds):
                configs.append(
                    ExpConfig("heston", payoff, "snn", MAIN_ORDER, width, depth, seed)
                )
                if depth == 3:
                    configs.append(ExpConfig("heston", payoff, "vnn", 1, width, depth, seed))
        for width, depth in [(5, 3), (10, 3), (20, 3), (10, 1), (10, 2)]:
            configs.append(ExpConfig("heston", payoff, "rnn", 1, width, depth, 0))
    return configs


def suite_scaling():
    """Choix de la normalisation des entrees (SNN, une graine)."""
    return [
        ExpConfig(model, payoff, "snn", sig_order=order, scaling=scaling)
        for model in ("heston", "fbergomi")
        for payoff in ("asian", "lookback")
        for order in (2, 4)
        for scaling in ("unit", "raw", "zscore")
    ]


def suite_quick():
    """Verification rapide du pipeline (2 epoques)."""
    return [
        ExpConfig("heston", "asian", "bs"),
        ExpConfig("heston", "asian", "siglin", sig_order=2),
        ExpConfig("heston", "asian", "vnn", epochs=2),
        ExpConfig("heston", "asian", "snn", sig_order=3, epochs=2),
        ExpConfig("heston", "asian", "rnn", epochs=2),
    ]


SUITES = {
    "main": suite_main,
    "orders": suite_orders,
    "archi": suite_archi,
    "scaling": suite_scaling,
    "quick": suite_quick,
}


def unique(configs):
    seen, out = set(), []
    for cfg in configs:
        if cfg.name not in seen:
            seen.add(cfg.name)
            out.append(cfg)
    return out


def measure_step_times(model="heston", payoff="asian", n_paths=3200, epochs_fnn=6, epochs_rnn=2):
    """Temps moyen d'un pas d'entrainement par architecture, mesure seul (un
    processus, un thread) et avec les variables d'entree chargees en memoire
    vive : on compare les couts de calcul, sans contention ni lecture disque."""
    torch.set_num_threads(1)
    spec = DataSpec(model)
    train, _ = load_paths(spec)
    as_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    d_s = as_tensor(np.diff(train.S[:n_paths], axis=1))
    xi = as_tensor(PAYOFFS[payoff]["make"]()(train.S[:n_paths]))
    rows = []
    setups = [("vnn", 1)] + [("snn", m) for m in range(2, MAX_ORDER[model] + 1)] + [("rnn", 1)]
    for hedger, order in setups:
        feats = load_features(spec, order)[0][:n_paths].clone()
        cls = LSTMHedger if hedger == "rnn" else FeedForwardHedger
        torch.manual_seed(0)
        net = cls(feats.shape[2])
        epochs = epochs_rnn if hedger == "rnn" else epochs_fnn
        train_hedger(net, feats[:640], d_s[:640], xi[:640], TrainConfig(epochs=1, n_evals=2))
        hist = train_hedger(net, feats, d_s, xi, TrainConfig(epochs=epochs, n_evals=2))
        rows.append(
            {
                "hedger": hedger,
                "order": order,
                "n_features": int(feats.shape[2]),
                "n_params": count_parameters(net),
                "ms_per_step": 1000 * hist["train_time"] / hist["total_steps"],
            }
        )
    (results_dir() / "timing.json").write_text(json.dumps(rows, indent=1))
    return rows
