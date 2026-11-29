# EA — Deep Hedging: Week 1

## 1. Context and scope

The broader project, as described in the preceding conversation, concerns deep hedging with memory, path signatures and comparison with recurrent networks (LSTMs). Week 1 appears to establish a European-call baseline under Black–Scholes before introducing path-dependent models. The original official document has not been independently reverified for this roadmap. No separate first-week assignment specification is available here.

### Recorded instructions

```text
- Implementer couverture
  + Delta exclusive
  + Deep hedging
    -> parramettre
    -> réseau neuronal pour strategie couver
    -> minimiser square
- EUR portefeuille
  + Pay off terminal
  + Simulation model BlackSchole
  option call -> trajectoire
```

### Interpretation and open questions

- Implement analytical delta-only hedging and neural-network hedging.
- Simulate Black–Scholes underlying trajectories and calculate European call terminal payoffs.
- Define a hedging portfolio and minimize squared terminal hedging error.
- `EUR portefeuille` is unresolved; it may refer to portfolio value, evolution or error. Confirm the wording with the supervisor.
- `Delta exclusive` is interpreted as hedging with the underlying and cash only; confirm.
- The architecture, numerical parameters, interest rate, transaction costs, probability measure and treatment of initial premium are not specified in the notes.

## 2. Mathematical framework

### 2.1 Black–Scholes dynamics

Under the physical measure P:

$$dS_t=\mu S_t\,dt+\sigma S_t\,dW_t.$$

Under the risk-neutral measure Q, assuming no dividends:

$$dS_t=rS_t\,dt+\sigma S_t\,dW_t^Q.$$

For the initial benchmark, use Q consistently for simulation and training. This is a proposed simplification, not a confirmed requirement. A physical-measure experiment can be added later; the discrete-time MSE-optimal hedge may depend on the simulation measure.

Let $t_i=iT/N$ and $\Delta t=T/N$. The exact GBM transition is

$$S_{i+1}=S_i\exp\left[(r-\tfrac12\sigma^2)\Delta t+\sigma\sqrt{\Delta t}Z_i\right],\quad Z_i\sim\mathcal N(0,1).$$

Generate independent normal increments across paths and time steps. Store paths in an array of shape `(M, N+1)`.

### 2.2 European call payoff and pricing

$$H=(S_T-K)^+ = \max(S_T-K,0).$$

For $\tau=T-t>0$ and $\sigma>0$:

$$d_1=\frac{\log(S_t/K)+(r+\sigma^2/2)\tau}{\sigma\sqrt{\tau}},\qquad d_2=d_1-\sigma\sqrt{\tau}.$$

$$C(t,S_t)=S_t\Phi(d_1)-Ke^{-r\tau}\Phi(d_2).$$

The Black–Scholes delta is

$$\Delta_t=\partial_S C(t,S_t)=\Phi(d_1).$$

At maturity use the payoff directly; do not evaluate the formula at $\tau=0$. Hedge positions are selected only at dates $t_0,\ldots,t_{N-1}$.

### 2.3 Self-financing hedging portfolio

Use the perspective of a short call seller who receives premium $p_0=C(0,S_0)$ and trades the stock and a cash account. Let $V_i$ denote wealth immediately before rebalancing and $\delta_i$ the number of shares held over $[t_i,t_{i+1}]$.

$$V_0=p_0,\qquad B_i=V_i-\delta_i S_i.$$

Without transaction costs:

$$V_{i+1}=\delta_i S_{i+1}+B_i e^{r\Delta t}.$$

The terminal hedging error (seller's net P&L) is

$$\epsilon=V_N-H.$$

For $r=0$ this simplifies to

$$V_N=p_0+\sum_{i=0}^{N-1}\delta_i(S_{i+1}-S_i).$$

Equivalently, using discounted prices $\tilde S_i=e^{-rt_i}S_i$:

$$e^{-rT}\epsilon=p_0+\sum_{i=0}^{N-1}\delta_i(\tilde S_{i+1}-\tilde S_i)-e^{-rT}H.$$

Use one convention consistently across strategies. Do not count the premium or payoff twice. Wealth is not the same as the option price at intermediate dates.

## 3. Proposed baseline parameters (not official)

| Parameter | Suggested value |
|---|---:|
| Initial stock price S0 | 100 |
| Strike K | 100 |
| Maturity T | 1 year |
| Annual volatility sigma | 0.20 |
| Risk-free rate r | 0 initially |
| Simulation drift | r (risk-neutral) |
| Hedging intervals N | 50 |
| Training paths | 50,000 |
| Validation paths | 10,000 |
| Test paths | 10,000 |
| Transaction costs | 0 |
| Initial premium | Fixed Black–Scholes price |
| Random seed | 42 (distinct split streams) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 512 |
| Epochs | 50 initially |

These are starting values, not calibrated or tested settings. Adjust to available compute and validation performance. With S0=K=100, sigma=0.20, T=1 and r=0, the analytical call price is approximately 7.9656 and initial delta approximately 0.5398.

## 4. Implementation tasks

### Notebook implementation audit

Reviewed `01_delta_hedging_black_scholes.ipynb` against this roadmap. Tasks 1–6 are implemented directly in the notebook, which now contains 29 code cells with saved outputs. Task 6 and its dependencies were checked using the existing trained checkpoint; training and its learning-curve outputs were preserved without retraining. Report tables, figures and parameters are exported to `results/week1_report/`. The notebook now uses its local simulation, pricing, delta and portfolio functions, without importing project package implementations.

- Task 1 is complete: `simulate_paths(S0, r, sigma, T, N, M, seed)` implements exact risk-neutral GBM, returns the grid and paths including S0, plots sample trajectories and terminal prices, and checks shape, positive finite prices, reproducibility and the terminal mean with a sampling-error tolerance. Independent streams from seed 42 generate 50,000 training, 10,000 validation and 10,000 test paths with 50 intervals. Nonzero-rate and zero-volatility checks also pass.
- Task 2 is complete: local `call_payoff`, `bs_call_price` and `bs_delta` functions implement the requested interfaces. Checks confirm payoffs [0, 0, 20] at prices [80, 100, 120], maturity pricing, baseline price 7.965567 and delta 0.539828. On 10,000 test paths, the discounted Monte Carlo price is 7.939654 with standard error 0.129467 (difference: -0.20 SE); the approximate 95% interval is [7.685899, 8.193409].
- Task 3 is complete: `portfolio_value(paths, positions, premium, r, dt)` uses PyTorch and returns the full self-financing wealth history. Checks cover input/output shapes, zero positions with cash interest, constant positions and the discounted-gains identity for varying positions. Terminal error is wealth minus payoff, and gradients of terminal MSE match the analytical derivative. Accounting checks use a nonzero rate (3%). Task 4 uses this local engine to evaluate the analytical delta strategy.
- Task 4 is complete using the local delta and portfolio functions. On the 10,000 Task 1 test paths with 50 intervals, mean P&L is -0.004182 and RMSE is 0.987095. Shape, initial wealth, terminal error and no-look-ahead checks pass. A separate common-path frequency experiment (seed 2027) compares N=10, 50, 100 and 250 using subsampled 500-step trajectories; terminal prices/payoffs are identical across grids. P&L standard deviations are 2.084353, 0.969918, 0.690167 and 0.441431, respectively. Tables and distribution/dispersion plots are saved. The full comparison with a trained strategy remains pending.
- Task 5 is complete in eight commented steps: reproducible data/settings, two input features, shared 2–32–32–1 sigmoid network, differentiable terminal-MSE loss, Adam training, learning curves, independent test evaluation and learned-versus-analytical hedge plots. The model has 1,185 parameters and was trained for 50 epochs with batch size 512, learning rate 0.001 and seed 42. Best epoch: 50; validation MSE: 1.009694; test MSE: 1.003755; test RMSE: 1.001876; test mean P&L: -0.007187. Training took 114.2 seconds on CPU in this run. Checkpoint: `results/week1_deep_hedging_best.pt`.
- Task 6 is complete: all three strategies use identical test paths, premium, payoff and float64 portfolio accounting. The table reports mean error, sample standard deviation, MSE, RMSE and 5th/50th/95th percentiles. RMSE is 12.9461 unhedged, 0.9871 for analytical delta and 1.0019 for deep hedging. Deep hedging reduces RMSE by 92.3% relative to unhedged, with RMSE 1.5% higher than analytical delta in this sample. This difference is descriptive, not a statistical-significance claim. P&L distributions, fixed-path portfolio trajectories, learning curves and hedge-grid figures are exported, alongside `strategy_metrics.csv` and `run_parameters.json`. Notebook sections explain discretization, finite-sample effects, architecture constraints, optimization and model assumptions.
- Removed optional drift and volatility-mismatch experiments and their discussion. Retained the frequency comparison required by Task 4.

### Task 1 — Simulate trajectories

- [x] Implement `simulate_paths(S0, r, sigma, T, N, M, seed)` using NumPy or PyTorch.
- [x] Return time grid and stock paths, including S0.
- [x] Plot a small sample of underlying trajectories and the terminal price histogram.
- [x] Validate positivity, shape, reproducibility and sample mean against $E_Q[S_T]=S_0e^{rT}$.
- [x] Generate independent training, validation and test sets.

### Task 2 — Pricing and terminal payoff

- [x] Implement `call_payoff(ST, K)`, `bs_call_price(S, K, tau, r, sigma)` and `bs_delta(...)`.
- [x] Compare discounted Monte Carlo mean payoff with analytical price, allowing for sampling error (report standard error).
- [x] Check payoff at terminal prices 80, 100 and 120 for K=100: 0, 0 and 20.
- [x] Check the analytical baseline price and delta above.

### Task 3 — Portfolio engine

- [x] Implement `portfolio_value(paths, positions, premium, r, dt)`.
- [x] Input paths have shape `(M,N+1)`; positions have shape `(M,N)`.
- [x] Implement self-financing wealth recursion or discounted gains.
- [x] Compute terminal error as wealth minus payoff.
- [x] Test zero positions (wealth grows at the risk-free rate) and constant positions against the analytical discounted-gains identity.
- [x] Ensure the engine is differentiable when used for training (no NumPy conversion or detaching tensors inside the loss computation).

### Task 4 — Analytical delta hedging

- [x] Calculate Black–Scholes delta at every trading date using only information available at that date.
- [x] Rebalance the stock position and update cash/wealth.
- [x] Evaluate terminal P&L on test paths.
- [x] Compare different rebalancing frequencies, e.g. N=10, 50, 100, 250. Under the ideal model and zero costs, finer hedging should generally reduce discretization error in aggregate.

### Task 5 — Deep hedging

Parameterize a shared feedforward network:

$$\delta_i^\theta=f_\theta(S_i/K,(T-t_i)/T).$$

Proposed architecture: `Linear(2,32) -> ReLU -> Linear(32,32) -> ReLU -> Linear(32,1) -> Sigmoid`.

The sigmoid constrains positions to (0,1), a reasonable baseline for a vanilla call under these assumptions, but not a universal deep-hedging constraint. Consider an unconstrained output if required. No signatures or LSTM are necessary for this proposed first baseline.

- [x] Build the model in PyTorch (`nn.Module`).
- [x] Predict one hedge position per path and trading date; use the same network weights at each date.
- [x] Compute differentiable portfolio wealth and terminal error.
- [x] Minimize the squared terminal error using Adam:

$$\mathcal L(\theta)=\frac1M\sum_{m=1}^M(V_N^{\theta,(m)}-H^{(m)})^2.$$

- [x] Monitor training and validation MSE; save the best validation checkpoint.
- [x] Evaluate only after training on an independent test set.
- [x] Compare learned positions against analytical delta over a grid of stock prices and remaining maturities.

The loss is on terminal replication error, not on the difference between neural-network and analytical deltas. Training against analytical delta would be supervised imitation rather than the intended direct hedging objective. If the supervisor wants to learn the premium too, introduce a separate trainable scalar and document the changed objective.

### Training pseudocode

```python
for epoch in range(epochs):
    model.train()
    for paths in train_loader:
        # paths: [batch, N+1]
        features = make_features(paths[:, :-1], times[:-1])
        positions = model(features).squeeze(-1)  # [batch, N]
        wealth = terminal_wealth(paths, positions, premium, r, dt)
        payoff = (paths[:, -1] - K).clamp_min(0)
        loss = ((wealth - payoff) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # Evaluate validation MSE without gradients; save best model.
```

This snippet remains illustrative pseudocode. The executed implementation is now in notebook Task 5: `make_features` constructs a `[batch,N,2]` tensor and `portfolio_value` supplies the differentiable wealth calculation.

### Task 6 — Evaluation and comparison

- [x] Compare unhedged, analytical delta and deep hedging strategies on identical test paths and initial premium.
- [x] Report mean error, standard deviation, MSE, RMSE and 5th/50th/95th percentiles.
- [x] Plot terminal P&L distributions, training/validation loss, example portfolio trajectories and learned versus analytical delta.
- [x] Record training time, parameters and random seeds.
- [x] Explain deviations: discrete rebalancing, finite samples, architecture constraints and optimization error.

Do not assume deep hedging must outperform Black–Scholes delta. Continuous-time delta replication is exact in the ideal model; discrete-time optimal hedging is a different problem. Empirical results must determine the comparison.

## 5. Suggested repository structure

```text
EA-DEEP-HEDGING/
  README.md
  configs/baseline.yaml
  src/
    black_scholes.py
    portfolio.py
    delta_hedging.py
    deep_hedging.py
    train.py
    evaluation.py
  tests/
    test_black_scholes.py
    test_portfolio.py
  notebooks/week1_baseline.ipynb
  results/
    figures/
    metrics.csv
```

Suggested dependencies: Python, NumPy, SciPy, PyTorch, Matplotlib and pytest. Adapt to the existing repository rather than replacing its structure blindly.

## 6. Suggested schedule

| Day | Work | Output |
|---|---|---|
| 1 | Confirm scope; simulate GBM; implement pricing/payoff | Validated simulator |
| 2 | Portfolio engine and analytical delta | Working benchmark |
| 3 | Neural network and differentiable loss | Trainable model |
| 4 | Train, tune using validation, run tests | Saved checkpoint |
| 5 | Compare on test data; document findings | Figures, metrics, reproducible notebook |

## 7. Week 1 completion checklist

- [x] Reproducible Black–Scholes simulation.
- [x] European call payoff and analytical price/delta.
- [x] Self-financing portfolio and terminal hedging error.
- [x] Analytical delta-only strategy.
- [x] Neural-network strategy trained with terminal MSE.
- [x] Fair out-of-sample comparison and plots.
- [x] Document assumptions and unresolved professor instructions.

## 8. Relevant reading and next milestone

- Black and Scholes (1973), *The Pricing of Options and Corporate Liabilities*.
- Buehler et al. (2019), *Deep Hedging* — neural-network strategies and risk objectives; the paper's general framework is broader than this MSE baseline.
- Abi Jaber and Gérard, *Hedging with Memory: Shallow and Deep Learning with Signatures* — reference identified in the preceding project discussion; bibliographic details should be checked against the official project materials.

For the broader project, the natural next step is to introduce path-dependent payoffs or dynamics, then compare history-aware strategies based on signatures and LSTMs. This is a suggested progression, not a verified Week 2 assignment.

## 9. Questions to confirm with the supervisor

1. What exactly does `EUR portefeuille` mean?
2. Does `Delta exclusive` mean a stock-and-cash delta hedge only?
3. Should the squared objective be terminal replication MSE, or another portfolio-error definition?
4. Should the initial premium be fixed or jointly optimized?
5. Are simulation parameters, measure, interest rates, transaction costs or architecture prescribed?
6. Are path signatures or LSTMs expected already in Week 1?

**Provenance:** This roadmap is based on the user's recorded task list and the preceding conversation's project summary. It is a proposed implementation specification, not an official assignment transcription. No code has been executed or empirical results generated as part of writing this document.
