# FPT Shape Engineering Workbench

The FPT Workbench is a Python desktop toolkit for engineering first-passage-time
(FPT) distributions by changing the **ordering** of a fixed set of right-jump
probabilities. The numerical routines are also available as an importable Python
API, so analyses and custom objectives can be run without the graphical UI.
The original Julia implementation remains in this directory as a reference.

## Install and launch

From this directory, create an environment and install the package:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Launch the desktop application with either:

```powershell
fpt-workbench
```

or:

```powershell
python -m fpt_workbench
```

The interface uses PySide6 and Matplotlib. The computational API can be used
from scripts and notebooks by importing `fpt_workbench`.

## Workbench workflow

1. Choose a lattice size and generate a disorder pool, or import a CSV containing
   one weight (`b_i`) per row. A single column heading is optional. Every weight
   must be finite and strictly between 0 and 1.
2. Select a target distribution. Set its parameters directly or auto-scale them
   using the estimated pool envelope.
3. Choose the number of stage-1 and stage-2 annealing iterations, then optimize.
   The stop button keeps and reports the best configuration found so far.
4. Export the best ordering as CSV with the columns `site_i,b_i`. Site indices
   are one-based; the exported sequence is the optimized ordering, not a new
   unordered pool.

Changing the generated-pool controls creates a new deterministic pool for the
selected seed. Imported pools are not regenerated when the seed changes.

## Numerical model

The lattice has sites `m=1,...,N`, a reflecting auxiliary site at `m=0`, and an
absorbing boundary at `m=N+1`. At site `i`, the walk steps right with
probability `b_i` and left with probability `1-b_i`. The walk starts at site 1.
Because every step changes parity, FPT probability is supported only at
`t = N, N+2, N+4, ...`.

`calc_exact_moments_no_stay` evaluates the mean and variance with first- and
second-moment recurrences in O(N). `calc_fpt_pdf_m1` propagates probability
exactly in time over the parity-compatible states and records absorption at the
right boundary. `mean_cdf_l1_and_ks` compares the target and engineered CDFs on
the allowed time support; the captured mass is the engineered probability
absorbed within the finite propagation window. The effective potential shown
in the UI is

```text
V(m) = sum(i=1..m) log((1 - b_i) / b_i),    V(0) = 0.
```

### Target construction

The target density is evaluated in log space at integer times on the parity
grid, normalized discretely, and truncated when 99.5% of the mass is reached.
The terminal propagation window extends 50 time steps beyond that cutoff, then
is renormalized. The default absolute cap is 50,000 time steps and is adjusted
to match the lattice parity. Degenerate parameter combinations fall back to a
point mass at `t=N`.

The included target families are Gamma, two-stage hypoexponential, Weibull,
shifted exponential, normal, Gumbel, logistic, Laplace, and scaled Beta. The
normal family is evaluated as a Gaussian density and then discretely normalized
on the FPT grid; it is not separately conditioned analytically before sampling.

### Optimization

The optimizer is a two-stage simulated annealer, seeded for reproducibility.

* **Stage 1** uses the exact O(N) moments to minimize
  `log(mu / mu_target)^2 + 2 * (CV - CV_target)^2`. It starts at temperature
  1 and cools geometrically to `1e-5`, proposing swaps between two distinct
  sites.
* **Stage 2** starts from the best stage-1 ordering and evaluates the exact
  parity-strict FPT distribution after each swap. The default objective is the
  mean absolute CDF difference over `t=N,N+2,...`. Proposals are global swaps
  with probability 0.75 and adjacent swaps with probability 0.25. Metropolis
  acceptance uses geometric cooling from `max(0.35 * initial_loss, 0.005)` to
  `1e-6`. The best-so-far result is returned, even if the run is stopped early.

The random-number seed, both iteration counts, progress stride, target mass
threshold, and target cap are explicit API parameters.

## Defaults and ranges

The GUI initially uses `N=60`, `a=0.025`, `b=0.975`, and seed `42`, then draws
`N` weights uniformly on `[a,b]`. Generated-pool controls retain the original
slider bounds: `N=10..100`; `a=0.005..0.945` in steps of `0.005`;
`b=0.055..0.995` in steps of `0.005`, with a minimum gap of `0.01`; and
seed `1..999`. The estimated envelope probes 5,000 greedy random swaps.

Annealing defaults are 20,000 stage-1 iterations, 6,000 stage-2 iterations,
and a draw stride of 60. The GUI ranges are 0..60,000 (step 2,000) for stage 1,
500..20,000 (step 500) for stage 2, and 10..400 (step 10) for draw stride.

Target parameter ranges are the original slider domains:

The `10^1..10^4.45` and `10^0.7..10^4.15` domains each use 500 log-spaced
values. The shift domain adds zero to 400 log-spaced values.

| Target | Parameters (range; default) |
|---|---|
| Gamma | Shape α: 1..40 (400 samples), 4; relative mean: `10^1..10^4.45`, 3,500; shift: 0 plus `10^1..10^4.15`, 60 |
| Hypoexponential (2-stage) | Slow scale β₁: `10^1..10^4.45`, 4,000; ratio β₂/β₁: 0.02..1 (300 samples), 0.35; shift as above, 60 |
| Weibull | Shape k: 1..8 (350 samples), 1.8; scale λ: `10^1..10^4.45`, 4,000; shift as above, 60 |
| Shifted exponential | Decay scale β: `10^1..10^4.45`, 5,000; shift as above, 60 |
| Normal | Location μ: `10^1..10^4.45`, 3,500; standard deviation σ: `10^0.7..10^4.15`, 1,500 |
| Gumbel | Location μ₀: `10^1..10^4.45`, 3,000; scale β: `10^0.7..10^4.15`, 1,200 |
| Logistic | Center μ₀: `10^1..10^4.45`, 3,500; scale s: `10^0.7..10^4.15`, 1,000 |
| Laplace | Peak μ₀: `10^1..10^4.45`, 3,500; scale b: `10^0.7..10^4.15`, 1,200 |
| Scaled Beta | Shapes α, β: 1..15 (281 samples each), 2 and 5; width W: `10^1..10^4.45`, 8,000 |

The GUI presents these domains as numeric controls; the ranges above are their
allowed minimum/maximum values. Auto-scaling estimates target parameters from
the measured fast-mean and minimum-CV envelope; it is a starting point, not a
guarantee that every target is reachable.

## Python API and custom loss functions

```python
from fpt_workbench import (
    build_target,
    import_weights_csv,
    optimize_weights,
    export_ordering_csv,
)

weights = import_weights_csv("weights.csv")
target = build_target(
    "Gamma (α ≥ 1)",
    (4.0, 3500.0, 60.0),
    n=len(weights),
)

def my_loss(context):
    # Arrays use pmf[t - 1] for the probability at integer time t.
    return context.cdf_l1 + 0.1 * abs(context.cv - target.cv)

result = optimize_weights(
    weights,
    target,
    loss_function=my_loss,
    loss_data={"objective": "cdf plus CV penalty"},
    seed=42,
)
export_ordering_csv("best_ordering.csv", result)
```

`loss_function` is an ordinary Python callable; it is invoked for each stage-2
candidate and returns a finite scalar to minimize. Stage 1 remains the built-in
moment-based pre-annealing step. The callable receives a `LossContext` with
`weights`, target and engineered PMF/CDF arrays, mean, variance, CV, CDF L1,
KS distance, captured mass, target mean/sigma/CV, stage, step, and
caller-supplied `user_data`.
Arrays are read-only views while the callback runs; copy any array that must be
retained as a snapshot after the callback returns. Raise an exception for
invalid callback input or return values; the optimizer reports callback errors
rather than silently reverting to its default loss. `progress_callback` can be
used to consume `OptimizationProgress` records independently of the desktop GUI.

## Tests

The focused unit tests use the Python standard-library test runner:

```powershell
python -m unittest discover -s tests -v
```

They cover exact propagation/moments, parity and target normalization, the
custom-loss contract, and CSV input/output. GUI rendering is intentionally kept
out of headless numerical tests.

## Preparing a Windows build

The package includes a PyInstaller spec and optional build dependency. When a
Windows executable is needed, install the build extra and run:

```powershell
python -m pip install -e ".[build]"
python -m PyInstaller --clean --noconfirm FPTWorkbench.spec
```

This produces a folder-based desktop application under `dist\fpt_workbench`.
No executable is built as part of this port or its tests.
