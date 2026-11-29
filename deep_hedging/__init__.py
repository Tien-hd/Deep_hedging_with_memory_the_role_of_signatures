"""Deep hedging avec memoire : le role des signatures.

Projet EA Quantitative Finance (Models, Data & Learning).

Etape 1 - Black-Scholes, payoff g(S_T) :
    black_scholes, simulate, hedging, networks, training
Etapes 2 a 4 - payoffs path-dependent, volatilite a memoire, signatures et LSTM :
    models      dynamiques risque-neutres (Black-Scholes, Heston, Bergomi fractionnaire)
    payoffs     call europeen, asiatique geometrique, lookback
    benchmarks  strategies de reference (deltas analytiques, Fourier dans Heston)
    signature   signatures tronquees (relation de Chen)
    features    variables d'entree des reseaux, mises en cache
    hedgers     reseaux feedforward / LSTM et strategie lineaire en la signature
    trainer     entrainement par couverture quadratique
    experiments configuration, execution et suites d'experiences
"""

from importlib import import_module

__all__ = [
    "benchmarks", "black_scholes", "experiments", "features", "hedgers", "hedging",
    "models", "networks", "payoffs", "signature", "simulate", "trainer", "training",
]


def __getattr__(name):
    """Load submodules on demand, keeping PyTorch out of BS-only workflows."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{name}", __name__)
    globals()[name] = module
    return module


def __dir__():
    return sorted(set(globals()) | set(__all__))
