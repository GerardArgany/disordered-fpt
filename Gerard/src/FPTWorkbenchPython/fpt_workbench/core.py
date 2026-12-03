"""Numerical model and optimization routines for the FPT workbench."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite, log, pi, sqrt
from threading import Event
from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta as beta_distribution
from scipy.stats import gamma as gamma_distribution
from scipy.stats import gumbel_r, laplace, logistic, norm, weibull_min

FloatArray = NDArray[np.float64]
LossFunction = Callable[["LossContext"], float]
ProgressFunction = Callable[["OptimizationProgress"], None]


@dataclass(frozen=True)
class ParameterSpec:
    """Slider-like parameter metadata retained from the original workbench."""

    name: str
    values: FloatArray
    default: float
    active: bool = True


@dataclass(frozen=True)
class DistributionSpec:
    """A target family, its parameter metadata, density, and auto-scaling rule."""

    name: str
    parameters: tuple[ParameterSpec, ParameterSpec, ParameterSpec]
    logpdf_builder: Callable[[tuple[float, float, float], int], Callable[[float], float]]
    autoscale: Callable[[float, float, float, int], tuple[float, float, float]]


@dataclass(frozen=True)
class TargetDistribution:
    """A parity-restricted target probability mass function and its statistics.

    ``pmf[t - 1]`` is the target probability at integer time ``t``.
    """

    pmf: FloatArray
    cdf: FloatArray
    mean: float
    sigma: float
    cv: float
    hit_cap: bool = False


@dataclass(frozen=True)
class LossContext:
    """Read-only NumPy views and metrics passed to a custom loss callback."""

    weights: FloatArray
    target_pmf: FloatArray
    target_cdf: FloatArray
    fpt_pmf: FloatArray
    fpt_cdf: FloatArray
    target_mean: float
    target_sigma: float
    target_cv: float
    mean: float
    variance: float
    cv: float
    cdf_l1: float
    ks: float
    captured_mass: float
    stage: str
    step: int
    user_data: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class OptimizationProgress:
    stage: str
    iteration: int
    total_iterations: int
    current_loss: float
    best_loss: float
    weights: FloatArray
    mean: float
    cv: float
    cdf_l1: float
    ks: float
    captured_mass: float


@dataclass(frozen=True)
class OptimizationResult:
    """Best configuration found and metrics needed to reproduce/report the run."""

    weights: FloatArray
    fpt_pmf: FloatArray
    loss: float
    mean: float
    variance: float
    cv: float
    cdf_l1: float
    ks: float
    captured_mass: float
    target: TargetDistribution
    stage1_history: tuple[tuple[int, float], ...]
    stage2_history: tuple[tuple[int, float, float], ...]
    iterations_completed: int
    stopped: bool


# The time and scale grids are also the parameter slider domains in the GUI.
LOG_TIME_RANGE = np.logspace(1.0, 4.45, 500)
LOG_SCALE_RANGE = np.logspace(0.7, 4.15, 500)
SHIFT_RANGE = np.concatenate(([0.0], np.logspace(1.0, 4.15, 400)))
UNUSED_PARAMETER = ParameterSpec("—", np.array([0.0, 1.0]), 0.0, False)


def _grid(low: float, high: float, count: int) -> FloatArray:
    return np.linspace(low, high, count)


def build_distribution_catalog() -> tuple[DistributionSpec, ...]:
    """Return the nine target families and their original defaults/ranges."""

    def gamma_logpdf(values: tuple[float, float, float], n: int):
        shape, relative_mean, shift = values
        scale = relative_mean / shape

        def evaluate(time: float) -> float:
            x = time - shift
            if x < 0:
                return -np.inf
            if x == 0:
                return -log(scale) if shape == 1 else -np.inf
            return float(gamma_distribution.logpdf(x, a=shape, scale=scale))

        return evaluate

    def gamma_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        cv = float(np.clip(cv_min + 0.10, 0.20, 0.85))
        shape = float(np.clip(1.0 / cv**2, 1.0, 40.0))
        relative_mean = float(np.clip(1.5 * mu_fast - n, 20.0, 25_000.0))
        return shape, relative_mean, float(n)

    def hypo_logpdf(values: tuple[float, float, float], _n: int):
        beta1, ratio, shift = values
        beta2 = ratio * beta1

        def evaluate(time: float) -> float:
            x = time - shift
            if x <= 0:
                return -np.inf
            if abs(beta1 - beta2) < 1e-6 * beta1:
                return log(x) - 2.0 * log(beta1) - x / beta1
            beta_max = max(beta1, beta2)
            beta_min = min(beta1, beta2)
            u = x * (1.0 / beta_min - 1.0 / beta_max)
            return -x / beta_max + log(-np.expm1(-u)) - log(beta_max - beta_min)

        return evaluate

    def hypo_autoscale(mu_fast: float, _cv_min: float, _mu_slow: float, n: int):
        ratio = 0.30
        target_mean = float(np.clip(2.2 * mu_fast, n + 40.0, 22_000.0))
        beta1 = float(np.clip((target_mean - n) / (1.0 + ratio), 20.0, 25_000.0))
        return beta1, ratio, float(n)

    def weibull_logpdf(values: tuple[float, float, float], _n: int):
        shape, scale, shift = values

        def evaluate(time: float) -> float:
            x = time - shift
            if x < 0:
                return -np.inf
            if x == 0:
                return -log(scale) if shape == 1 else -np.inf
            return float(weibull_min.logpdf(x, c=shape, scale=scale))

        return evaluate

    def weibull_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        shape = float(np.clip(1.0 / max(cv_min + 0.08, 0.25), 1.05, 6.0))
        scale = float(np.clip(1.6 * mu_fast - n, 20.0, 25_000.0))
        return shape, scale, float(n)

    def exponential_logpdf(values: tuple[float, float, float], _n: int):
        scale, shift, _ = values

        def evaluate(time: float) -> float:
            return -np.inf if time < shift else -(time - shift) / scale - log(scale)

        return evaluate

    def exponential_autoscale(mu_fast: float, _cv_min: float, _mu_slow: float, n: int):
        return float(np.clip(2.8 * mu_fast, 20.0, 25_000.0)), float(n), 0.0

    def normal_logpdf(values: tuple[float, float, float], _n: int):
        mean, sigma, _ = values
        return lambda time: float(norm.logpdf(time, loc=mean, scale=sigma))

    def normal_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        mean = float(np.clip(1.25 * mu_fast, n + 20.0, 25_000.0))
        sigma = float(np.clip(mean * max(cv_min + 0.05, 0.25), 10.0, 12_000.0))
        return mean, sigma, 0.0

    def gumbel_logpdf(values: tuple[float, float, float], _n: int):
        location, scale, _ = values
        return lambda time: float(gumbel_r.logpdf(time, loc=location, scale=scale))

    def gumbel_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        target_mean = float(np.clip(1.5 * mu_fast, n + 20.0, 25_000.0))
        cv = float(np.clip(cv_min + 0.08, 0.25, 0.75))
        scale = float(np.clip(cv * target_mean * sqrt(6.0) / pi, 10.0, 12_000.0))
        location = float(np.clip(target_mean - 0.5772156649 * scale, 10.0, 25_000.0))
        return location, scale, 0.0

    def logistic_logpdf(values: tuple[float, float, float], _n: int):
        location, scale, _ = values
        return lambda time: float(logistic.logpdf(time, loc=location, scale=scale))

    def logistic_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        location = float(np.clip(1.35 * mu_fast, n + 20.0, 25_000.0))
        cv = float(np.clip(cv_min + 0.06, 0.25, 0.65))
        scale = float(np.clip(cv * location * sqrt(3.0) / pi, 10.0, 12_000.0))
        return location, scale, 0.0

    def laplace_logpdf(values: tuple[float, float, float], _n: int):
        location, scale, _ = values
        return lambda time: float(laplace.logpdf(time, loc=location, scale=scale))

    def laplace_autoscale(mu_fast: float, cv_min: float, _mu_slow: float, n: int):
        location = float(np.clip(1.4 * mu_fast, n + 20.0, 25_000.0))
        cv = float(np.clip(cv_min + 0.08, 0.25, 0.70))
        scale = float(np.clip(cv * location / sqrt(2.0), 10.0, 12_000.0))
        return location, scale, 0.0

    def beta_logpdf(values: tuple[float, float, float], n: int):
        shape_a, shape_b, width = values
        log_width = log(width)

        def evaluate(time: float) -> float:
            unit_time = (time - n) / width
            if unit_time < 0 or unit_time > 1:
                return -np.inf
            if unit_time == 0 and shape_a != 1:
                return -np.inf
            if unit_time == 1 and shape_b != 1:
                return -np.inf
            return float(beta_distribution.logpdf(unit_time, a=shape_a, b=shape_b) - log_width)

        return evaluate

    def beta_autoscale(mu_fast: float, _cv_min: float, _mu_slow: float, n: int):
        shape_a, shape_b = 2.0, 5.0
        mean_unit = shape_a / (shape_a + shape_b)
        width = float(np.clip((1.5 * mu_fast - n) / mean_unit, 50.0, 25_000.0))
        return shape_a, shape_b, width

    return (
        DistributionSpec(
            "Gamma (α ≥ 1)",
            (ParameterSpec("Shape α (≥1)", _grid(1, 40, 400), 4.0),
             ParameterSpec("Rel. Mean μ₀", LOG_TIME_RANGE, 3500.0),
             ParameterSpec("Shift t₀", SHIFT_RANGE, 60.0)),
            gamma_logpdf, gamma_autoscale,
        ),
        DistributionSpec(
            "Hypoexponential (2-Stage)",
            (ParameterSpec("Slow Scale β₁", LOG_TIME_RANGE, 4000.0),
             ParameterSpec("Ratio β₂/β₁", _grid(0.02, 1.0, 300), 0.35),
             ParameterSpec("Shift t₀", SHIFT_RANGE, 60.0)),
            hypo_logpdf, hypo_autoscale,
        ),
        DistributionSpec(
            "Weibull (k ≥ 1)",
            (ParameterSpec("Shape k (≥1)", _grid(1, 8, 350), 1.8),
             ParameterSpec("Scale λ", LOG_TIME_RANGE, 4000.0),
             ParameterSpec("Shift t₀", SHIFT_RANGE, 60.0)),
            weibull_logpdf, weibull_autoscale,
        ),
        DistributionSpec(
            "Shifted Exponential",
            (ParameterSpec("Decay Scale β", LOG_TIME_RANGE, 5000.0),
             ParameterSpec("Shift t₀", SHIFT_RANGE, 60.0),
             UNUSED_PARAMETER),
            exponential_logpdf, exponential_autoscale,
        ),
        DistributionSpec(
            "Truncated Normal",
            (ParameterSpec("Location μ", LOG_TIME_RANGE, 3500.0),
             ParameterSpec("Std Dev σ", LOG_SCALE_RANGE, 1500.0),
             UNUSED_PARAMETER),
            normal_logpdf, normal_autoscale,
        ),
        DistributionSpec(
            "Gumbel",
            (ParameterSpec("Mode μ₀", LOG_TIME_RANGE, 3000.0),
             ParameterSpec("Scale β", LOG_SCALE_RANGE, 1200.0),
             UNUSED_PARAMETER),
            gumbel_logpdf, gumbel_autoscale,
        ),
        DistributionSpec(
            "Logistic",
            (ParameterSpec("Center μ₀", LOG_TIME_RANGE, 3500.0),
             ParameterSpec("Scale s", LOG_SCALE_RANGE, 1000.0),
             UNUSED_PARAMETER),
            logistic_logpdf, logistic_autoscale,
        ),
        DistributionSpec(
            "Laplace",
            (ParameterSpec("Peak μ₀", LOG_TIME_RANGE, 3500.0),
             ParameterSpec("Scale b", LOG_SCALE_RANGE, 1200.0),
             UNUSED_PARAMETER),
            laplace_logpdf, laplace_autoscale,
        ),
        DistributionSpec(
            "Scaled Beta (α, β ≥ 1)",
            (ParameterSpec("Shape α (≥1)", _grid(1, 15, 281), 2.0),
             ParameterSpec("Shape β (≥1)", _grid(1, 15, 281), 5.0),
             ParameterSpec("Width W", LOG_TIME_RANGE, 8000.0)),
            beta_logpdf, beta_autoscale,
        ),
    )


def validate_weights(weights: Sequence[float]) -> FloatArray:
    """Return a float copy after checking that every transition is valid."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("weights must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0) or np.any(values >= 1.0):
        raise ValueError("each weight must be finite and strictly between 0 and 1")
    return values.copy()


def calc_exact_moments_no_stay(weights: Sequence[float]) -> tuple[float, float]:
    """Calculate the exact mean and variance in O(N) for a fixed ordering."""
    b = validate_weights(weights)
    n = b.size
    tau = np.empty(n + 1, dtype=np.float64)
    tau[0] = 1.0
    for site in range(1, n + 1):
        probability = b[site - 1]
        tau[site] = (1.0 + (1.0 - probability) * tau[site - 1]) / probability

    tail_sums = np.cumsum(tau[::-1])[::-1]
    tau2 = np.empty(n + 1, dtype=np.float64)
    tau2[0] = 2.0 * tail_sums[0] - 1.0
    for site in range(1, n + 1):
        probability = b[site - 1]
        tau2[site] = (
            2.0 * tail_sums[site] - 1.0 + (1.0 - probability) * tau2[site - 1]
        ) / probability

    mean = float(tail_sums[1])
    variance = float(np.sum(tau2[1:]) - mean**2)
    if not isfinite(mean) or not isfinite(variance) or variance <= 0.0:
        return float("inf"), float("inf")
    return mean, variance


def calc_fpt_pdf_m1(
    weights: Sequence[float], t_max: int
) -> FloatArray:
    """Propagate the exact first-passage distribution on its parity support.

    The auxiliary reflecting site is m=0, the walk starts at m=1, and m=N+1
    is absorbing. Probability is recorded only at physically allowed times.
    """
    b = validate_weights(weights)
    n = b.size
    if t_max < 1:
        raise ValueError("t_max must be positive")
    pdf = np.zeros(t_max, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.float64)
    p_next = np.zeros(n + 1, dtype=np.float64)
    p[1] = 1.0
    d = 1.0 - b

    for time in range(1, t_max + 1):
        odd_time = time % 2 == 1
        start = 1 if odd_time else 0
        target_start = 0 if odd_time else 1
        p_next[target_start::2] = 0.0

        # Absorption from site N is possible only when the parity permits it.
        start_julia_index = 2 if odd_time else 1
        if time >= n and ((n + 1 - start_julia_index) & 1) == 0:
            at_boundary = p[n]
            pdf[time - 1] = at_boundary * b[n - 1]
            p_next[n - 1] += at_boundary * d[n - 1]

        if not odd_time:
            p_next[1] += p[0]
            start = 2

        # Each active site has the same parity; slices implement its two moves.
        high = min(n, 1 + time)
        if start < high:
            source = p[start:high:2]
            right_probability = b[start - 1:high - 1:2]
            left_probability = d[start - 1:high - 1:2]
            p_next[start + 1:high + 1:2] += source * right_probability
            p_next[start - 1:high - 1:2] += source * left_probability
        p, p_next = p_next, p
    return pdf


def effective_potential(weights: Sequence[float]) -> FloatArray:
    """Return V(m)=sum(log((1-b_k)/b_k)) for m=0..N."""
    b = validate_weights(weights)
    clipped = np.clip(b, 1e-12, 1.0 - 1e-12)
    return np.concatenate(([0.0], np.cumsum(np.log((1.0 - clipped) / clipped))))


def mean_cdf_l1_and_ks(
    pdf: Sequence[float], target_cdf: Sequence[float], n: int
) -> tuple[float, float, float]:
    """Return parity-support mean CDF L1, KS distance, and captured mass."""
    probabilities = np.asarray(pdf, dtype=np.float64)
    target = np.asarray(target_cdf, dtype=np.float64)
    if probabilities.ndim != 1 or target.ndim != 1 or probabilities.size != target.size:
        raise ValueError("pdf and target_cdf must be one-dimensional arrays of equal length")
    if n < 1:
        raise ValueError("n must be positive")
    indices = np.arange(n - 1, probabilities.size, 2)
    if indices.size == 0:
        return 0.0, 0.0, 0.0
    engineered_cdf = np.cumsum(probabilities)
    differences = np.abs(engineered_cdf[indices] - target[indices])
    captured = float(engineered_cdf[indices[-1]])
    return float(np.mean(differences)), float(np.max(differences)), captured


def probe_pool_envelope(
    pool: Sequence[float], n_steps: int = 5_000, seed: int = 42
) -> tuple[float, float, float, float]:
    """Estimate fast-mean and low-CV limits using greedy random swaps."""
    initial = validate_weights(pool)
    if n_steps < 0:
        raise ValueError("n_steps cannot be negative")
    rng = np.random.default_rng(seed)
    n = initial.size

    fast = rng.permutation(initial)
    mean_fast, variance_fast = calc_exact_moments_no_stay(fast)
    if n > 1:
        for _ in range(n_steps):
            i, j = _random_distinct_pair(rng, n)
            fast[i], fast[j] = fast[j], fast[i]
            mean, variance = calc_exact_moments_no_stay(fast)
            if mean < mean_fast:
                mean_fast, variance_fast = mean, variance
            else:
                fast[i], fast[j] = fast[j], fast[i]

    cv_min = sqrt(variance_fast) / mean_fast if isfinite(mean_fast) else 1.0
    low_cv = fast.copy()
    if n > 1:
        for _ in range(n_steps):
            i, j = _random_distinct_pair(rng, n)
            low_cv[i], low_cv[j] = low_cv[j], low_cv[i]
            mean, variance = calc_exact_moments_no_stay(low_cv)
            cv = sqrt(variance) / mean if isfinite(mean) else float("inf")
            if cv < cv_min:
                cv_min = cv
            else:
                low_cv[i], low_cv[j] = low_cv[j], low_cv[i]

    mean_slow, variance_slow = calc_exact_moments_no_stay(np.sort(initial))
    cv_slow = sqrt(variance_slow) / mean_slow if isfinite(mean_slow) else 1.0
    return mean_fast, cv_min, mean_slow, cv_slow


def _random_distinct_pair(rng: np.random.Generator, n: int) -> tuple[int, int]:
    first = int(rng.integers(n))
    second = int(rng.integers(n - 1))
    if second >= first:
        second += 1
    return first, second


def generate_parity_target(
    logpdf: Callable[[float], float],
    n: int,
    mass_threshold: float = 0.995,
    absolute_cap: int = 50_000,
) -> TargetDistribution:
    """Discretize and normalize a log-density on times N,N+2,... robustly."""
    if n < 1 or absolute_cap < n + 40:
        raise ValueError("require n >= 1 and absolute_cap >= n + 40")
    if not 0.0 < mass_threshold < 1.0:
        raise ValueError("mass_threshold must be strictly between 0 and 1")
    cap = absolute_cap if (absolute_cap - n) % 2 == 0 else absolute_cap - 1
    times = np.arange(n, cap + 1, 2, dtype=np.int64)
    log_probabilities = np.fromiter(
        (float(logpdf(float(time))) for time in times),
        dtype=np.float64,
        count=times.size,
    )
    finite = np.isfinite(log_probabilities)
    if not np.any(finite):
        pmf = np.zeros(n + 40, dtype=np.float64)
        pmf[n - 1] = 1.0
        cdf = np.cumsum(pmf)
        return TargetDistribution(pmf, cdf, float(n), 0.0, 0.0, True)

    max_log_probability = float(np.max(log_probabilities[finite]))
    weights = np.zeros(times.size, dtype=np.float64)
    weights[finite] = np.exp(log_probabilities[finite] - max_log_probability)
    weights /= np.sum(weights)
    cutoff_index = int(np.searchsorted(np.cumsum(weights), mass_threshold, side="left"))
    cutoff_index = min(cutoff_index, times.size - 1)
    cutoff_time = int(times[cutoff_index])
    t_max = min(cutoff_time + 50, cap)
    if (t_max - n) % 2:
        t_max -= 1
    t_max = max(t_max, n + 40)

    pmf = np.zeros(t_max, dtype=np.float64)
    support_count = (t_max - n) // 2 + 1
    retained = weights[:support_count]
    if retained.sum() > 0.0:
        retained = retained / retained.sum()
    pmf[n - 1:t_max:2] = retained
    times_kept = np.arange(n, t_max + 1, 2, dtype=np.float64)
    mean = float(np.dot(times_kept, retained))
    second_moment = float(np.dot(times_kept**2, retained))
    variance = max(second_moment - mean**2, 0.0)
    sigma = sqrt(variance)
    cv = sigma / mean if mean > 0 else 0.0
    return TargetDistribution(
        pmf, np.cumsum(pmf), mean, sigma, cv, cutoff_index == times.size - 1
    )


def build_target(
    distribution_name: str,
    parameters: Sequence[float],
    n: int,
    mass_threshold: float = 0.995,
    absolute_cap: int = 50_000,
) -> TargetDistribution:
    """Build a target using one of :func:`build_distribution_catalog` families."""
    catalog = {spec.name: spec for spec in build_distribution_catalog()}
    if distribution_name not in catalog:
        raise ValueError(f"unknown target distribution: {distribution_name}")
    values = tuple(float(value) for value in parameters)
    if len(values) != 3 or not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain three finite values")
    spec = catalog[distribution_name]
    for value, parameter in zip(values, spec.parameters):
        if parameter.active and not (
            float(np.min(parameter.values)) <= value <= float(np.max(parameter.values))
        ):
            raise ValueError(
                f"{parameter.name} must be in "
                f"[{np.min(parameter.values):g}, {np.max(parameter.values):g}]"
            )
    logpdf = spec.logpdf_builder(values, n)
    return generate_parity_target(logpdf, n, mass_threshold, absolute_cap)


def _readonly(array: FloatArray) -> FloatArray:
    view = array.view()
    view.setflags(write=False)
    return view


def _callback_loss(
    loss_function: LossFunction,
    weights: FloatArray,
    fpt_pmf: FloatArray,
    target: TargetDistribution,
    mean: float,
    variance: float,
    cdf_l1: float,
    ks: float,
    captured_mass: float,
    step: int,
    user_data: Mapping[str, object],
) -> float:
    context = LossContext(
        weights=_readonly(weights),
        target_pmf=_readonly(target.pmf),
        target_cdf=_readonly(target.cdf),
        fpt_pmf=_readonly(fpt_pmf),
        fpt_cdf=_readonly(np.cumsum(fpt_pmf)),
        target_mean=target.mean,
        target_sigma=target.sigma,
        target_cv=target.cv,
        mean=mean,
        variance=variance,
        cv=sqrt(variance) / mean if isfinite(mean) and mean > 0 else float("inf"),
        cdf_l1=cdf_l1,
        ks=ks,
        captured_mass=captured_mass,
        stage="full_distribution",
        step=step,
        user_data=user_data,
    )
    loss = float(loss_function(context))
    if not isfinite(loss):
        raise ValueError("custom loss function must return a finite scalar")
    return loss


def optimize_weights(
    weights: Sequence[float],
    target: TargetDistribution,
    *,
    stage1_iterations: int = 20_000,
    stage2_iterations: int = 6_000,
    draw_stride: int = 60,
    seed: int = 42,
    loss_function: LossFunction | None = None,
    loss_data: Mapping[str, object] | None = None,
    progress_callback: ProgressFunction | None = None,
    stop_event: Event | None = None,
) -> OptimizationResult:
    """Optimize an ordering with moment pre-annealing then full-PDF annealing.

    The optional callback replaces the default stage-2 mean-CDF-L1 objective.
    It receives all sampled distributions and moments as a ``LossContext``.
    """
    pool = validate_weights(weights)
    n = pool.size
    if n < 2:
        raise ValueError("optimization requires at least two weights")
    target_pmf = np.asarray(target.pmf, dtype=np.float64)
    target_cdf = np.asarray(target.cdf, dtype=np.float64)
    if target_pmf.ndim != 1 or target_cdf.shape != target_pmf.shape:
        raise ValueError("target PMF and CDF must be equal-length one-dimensional arrays")
    if (
        not np.all(np.isfinite(target_pmf))
        or np.any(target_pmf < 0.0)
        or not np.isclose(target_pmf.sum(), 1.0, rtol=1e-8, atol=1e-10)
        or not np.allclose(target_cdf, np.cumsum(target_pmf), rtol=1e-8, atol=1e-10)
    ):
        raise ValueError("target PMF/CDF must be finite, normalized, and mutually consistent")
    if target_pmf.size < n:
        raise ValueError("target must include at least the ballistic time N")
    unsupported = np.ones(target_pmf.size, dtype=bool)
    unsupported[n - 1::2] = False
    if np.any(target_pmf[unsupported] > 1e-12):
        raise ValueError("target probability must be supported only at t=N,N+2,...")
    if (
        not isfinite(target.mean)
        or target.mean <= 0.0
        or not isfinite(target.sigma)
        or target.sigma < 0.0
        or not isfinite(target.cv)
        or target.cv < 0.0
    ):
        raise ValueError("target moments must be finite with positive mean and nonnegative spread")
    if stage1_iterations < 0 or stage2_iterations < 0:
        raise ValueError("iteration counts cannot be negative")
    if draw_stride < 1:
        raise ValueError("draw_stride must be positive")

    rng = np.random.default_rng(seed + 10_000)
    user_data = {} if loss_data is None else dict(loss_data)
    current = rng.permutation(pool)
    best = current.copy()
    target_mean = target.mean
    target_cv = target.cv
    stage1_history: list[tuple[int, float]] = []
    stage2_history: list[tuple[int, float, float]] = []
    completed = 0
    stopped = False

    def moment_loss(candidate: FloatArray) -> float:
        mean, variance = calc_exact_moments_no_stay(candidate)
        if not isfinite(mean):
            return 1e6
        cv = sqrt(variance) / mean
        return (log(mean / target_mean)) ** 2 + 2.0 * (cv - target_cv) ** 2

    current_loss = moment_loss(current)
    best_loss = current_loss
    if stage1_iterations:
        temperature = 1.0
        cooling = (1e-5 / 1.0) ** (1.0 / stage1_iterations)
        report_stride = max(1, stage1_iterations // 35)
        for iteration in range(1, stage1_iterations + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            i, j = _random_distinct_pair(rng, n)
            current[i], current[j] = current[j], current[i]
            proposed = moment_loss(current)
            difference = proposed - current_loss
            if difference <= 0.0 or rng.random() < exp(-difference / temperature):
                current_loss = proposed
                if current_loss < best_loss:
                    best_loss = current_loss
                    best[:] = current
            else:
                current[i], current[j] = current[j], current[i]
            temperature *= cooling
            completed = iteration
            if iteration % report_stride == 0 or iteration == stage1_iterations:
                stage1_history.append((iteration, current_loss))
                if progress_callback is not None:
                    mean, variance = calc_exact_moments_no_stay(best)
                    best_pdf = calc_fpt_pdf_m1(best, target.pmf.size)
                    l1, ks, captured = mean_cdf_l1_and_ks(best_pdf, target.cdf, n)
                    progress_callback(OptimizationProgress(
                        "moments", iteration, stage1_iterations, current_loss, best_loss,
                        best.copy(), mean,
                        sqrt(variance) / mean if isfinite(mean) else float("nan"),
                        l1, ks, captured,
                    ))

    current = best.copy()
    current_pdf = calc_fpt_pdf_m1(current, target.pmf.size)
    current_mean, current_variance = calc_exact_moments_no_stay(current)
    current_l1, current_ks, current_mass = mean_cdf_l1_and_ks(
        current_pdf, target.cdf, n
    )
    if loss_function is None:
        current_full_loss = current_l1
    else:
        current_full_loss = _callback_loss(
            loss_function, current, current_pdf, target, current_mean, current_variance,
            current_l1, current_ks, current_mass, completed, user_data,
        )

    best = current.copy()
    best_pdf = current_pdf.copy()
    best_loss = current_full_loss
    best_mean, best_variance = current_mean, current_variance
    best_l1, best_ks, best_mass = current_l1, current_ks, current_mass
    start_temperature = max(0.35 * current_full_loss, 5e-3)
    end_temperature = 1e-6
    cooling = (
        (end_temperature / start_temperature) ** (1.0 / stage2_iterations)
        if stage2_iterations
        else 1.0
    )
    temperature = start_temperature
    accepted = 0

    for iteration in range(1, stage2_iterations + 1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            break
        if rng.random() < 0.75:
            i, j = _random_distinct_pair(rng, n)
        else:
            i = int(rng.integers(n - 1))
            j = i + 1

        current[i], current[j] = current[j], current[i]
        proposed_pdf = calc_fpt_pdf_m1(current, target.pmf.size)
        proposed_mean, proposed_variance = calc_exact_moments_no_stay(current)
        proposed_l1, proposed_ks, proposed_mass = mean_cdf_l1_and_ks(
            proposed_pdf, target.cdf, n
        )
        proposed_loss = proposed_l1 if loss_function is None else _callback_loss(
            loss_function, current, proposed_pdf, target,
            proposed_mean, proposed_variance, proposed_l1, proposed_ks,
            proposed_mass, completed + iteration, user_data,
        )
        difference = proposed_loss - current_full_loss

        if difference <= 0.0 or rng.random() < exp(-difference / temperature):
            current_full_loss = proposed_loss
            current_pdf = proposed_pdf
            current_mean, current_variance = proposed_mean, proposed_variance
            current_l1, current_ks, current_mass = proposed_l1, proposed_ks, proposed_mass
            accepted += 1
            if current_full_loss < best_loss:
                best_loss = current_full_loss
                best = current.copy()
                best_pdf = current_pdf.copy()
                best_mean, best_variance = current_mean, current_variance
                best_l1, best_ks, best_mass = current_l1, current_ks, current_mass
        else:
            current[i], current[j] = current[j], current[i]

        temperature *= cooling
        completed += 1
        if iteration % draw_stride == 0 or iteration == stage2_iterations:
            stage2_history.append((completed, current_full_loss, best_loss))
            if progress_callback is not None:
                progress_callback(OptimizationProgress(
                    "full_distribution", iteration, stage2_iterations,
                    current_full_loss, best_loss, current.copy(),
                    current_mean,
                    sqrt(current_variance) / current_mean
                    if isfinite(current_mean) else float("nan"),
                    current_l1, current_ks, current_mass,
                ))

    return OptimizationResult(
        weights=best.copy(),
        fpt_pmf=best_pdf,
        loss=best_loss,
        mean=best_mean,
        variance=best_variance,
        cv=sqrt(best_variance) / best_mean if isfinite(best_mean) else float("nan"),
        cdf_l1=best_l1,
        ks=best_ks,
        captured_mass=best_mass,
        target=target,
        stage1_history=tuple(stage1_history),
        stage2_history=tuple(stage2_history),
        iterations_completed=completed,
        stopped=stopped,
    )
