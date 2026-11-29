"""Les deux pipelines d'apprentissage de la strategie de couverture.

(a) ``train_supervised_delta`` : regression du delta de Black-Scholes
    (labels = dP/dS) sur les etats (t_i, S_i) visites par les trajectoires.
    Simple verification : suppose la solution connue.

(b) ``train_deep_hedger`` : deep hedging (Buehler et al. 2019). Aucun label :
    on retropropage a travers la recursion du portefeuille et on minimise
    E[ loss(V_T - g(S_T)) ] (quadratique par defaut).

Les deux partagent le meme generateur de donnees (GBM exact) et le meme
reseau feedforward ``FeedForwardNet`` d'entrees (T - t_i, ln(S_i/K)).
"""

from __future__ import annotations

import numpy as np
import torch

from .black_scholes import bs_delta
from .networks import make_features


def simulate_gbm_torch(n_paths, n_steps, T, s0, mu, sigma, generator=None):
    """Trajectoires GBM en torch, shape (n_paths, n_steps + 1)."""
    dt = T / n_steps
    z = torch.randn(n_paths, n_steps, generator=generator)
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = torch.cat(
        [torch.zeros(n_paths, 1), torch.cumsum(log_inc, dim=1)], dim=1
    )
    return s0 * torch.exp(log_paths)


# ---------------------------------------------------------------------------
# (a) Apprentissage supervise du delta
# ---------------------------------------------------------------------------

def train_supervised_delta(
    model,
    *,
    K,
    T,
    s0,
    mu,
    sigma,
    r=0.0,
    q=0.0,
    n_paths=10_000,
    n_steps=50,
    epochs=20,
    batch_size=4096,
    lr=1e-3,
    seed=0,
):
    """Regression MSE du delta BS sur les etats visites par les trajectoires."""
    gen = torch.Generator().manual_seed(seed)
    paths = simulate_gbm_torch(n_paths, n_steps, T, s0, mu, sigma, generator=gen)
    t_grid = torch.linspace(0.0, T, n_steps + 1)
    # Etats (t_i, S_i) pour i < N (le delta en T n'est pas utilise en couverture)
    tau = (T - t_grid[:-1]).repeat(n_paths, 1).reshape(-1)
    s = paths[:, :-1].reshape(-1)
    x = make_features(tau, s, K)
    y = torch.as_tensor(
        bs_delta(s.numpy(), K, tau.numpy(), r=r, sigma=sigma, q=q), dtype=torch.float32
    ).unsqueeze(-1)

    dataset = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=gen
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        epoch_loss, n_seen = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = torch.mean((model(xb) - yb) ** 2)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
            n_seen += len(xb)
        history.append(epoch_loss / n_seen)
    return history


# ---------------------------------------------------------------------------
# (b) Deep hedging : minimisation du risque du PnL terminal
# ---------------------------------------------------------------------------

def wealth_recursion_torch(model, paths, t_grid, K, v0, r=0.0, q=0.0):
    """Recursion auto-financee V_{i+1} = V_i + [rV_i - (r-q) d_i S_i] dt + d_i dS_i,

    avec delta_i = model(T - t_i, ln(S_i/K)). Differentiable en theta.
    """
    n_paths, n_dates = paths.shape
    T = t_grid[-1]
    v = torch.full((n_paths,), float(v0))
    deltas = []
    for i in range(n_dates - 1):
        dt = t_grid[i + 1] - t_grid[i]
        s_i = paths[:, i]
        x = make_features(torch.full_like(s_i, float(T - t_grid[i])), s_i, K)
        delta_i = model(x).squeeze(-1)
        deltas.append(delta_i)
        v = v + (r * v - (r - q) * delta_i * s_i) * dt + delta_i * (
            paths[:, i + 1] - s_i
        )
    return v, torch.stack(deltas, dim=1)


def train_deep_hedger(
    model,
    payoff_fn_torch,
    *,
    K,
    T,
    s0,
    mu,
    sigma,
    v0,
    r=0.0,
    q=0.0,
    n_steps=50,
    epochs=40,
    paths_per_epoch=8192,
    batch_size=2048,
    lr=1e-3,
    loss_fn=None,
    seed=0,
):
    """Minimise E[ loss(V_T - g(S)) ] par Adam sur des trajectoires simulees.

    ``payoff_fn_torch`` prend le tenseur de trajectoires (batch, N+1) et
    renvoie g, shape (batch,). ``loss_fn`` : par defaut le quadratique x -> x^2 ;
    remplacable par une mesure de risque convexe (entropique, CVaR, ...).
    """
    if loss_fn is None:
        loss_fn = lambda x: x**2  # couverture quadratique
    gen = torch.Generator().manual_seed(seed)
    t_grid = torch.linspace(0.0, T, n_steps + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        paths = simulate_gbm_torch(
            paths_per_epoch, n_steps, T, s0, mu, sigma, generator=gen
        )
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, paths_per_epoch, batch_size):
            batch = paths[start : start + batch_size]
            optimizer.zero_grad()
            v_T, _ = wealth_recursion_torch(model, batch, t_grid, K, v0, r=r, q=q)
            loss = torch.mean(loss_fn(v_T - payoff_fn_torch(batch)))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        history.append(epoch_loss / n_batches)
    return history


def nn_delta_fn(model, T, K):
    """Adapte un reseau entraine a l'interface numpy de ``delta_hedge_backtest``."""

    def delta_fn(t, s):
        s_t = torch.as_tensor(s, dtype=torch.float32)
        tau = torch.full_like(s_t, float(T - t))
        with torch.no_grad():
            return model(make_features(tau, s_t, K)).squeeze(-1).numpy()

    return delta_fn
