"""Importable FPT shape-engineering toolkit."""

from .core import (
    DistributionSpec,
    LossContext,
    OptimizationProgress,
    OptimizationResult,
    ParameterSpec,
    TargetDistribution,
    build_distribution_catalog,
    build_target,
    calc_exact_moments_no_stay,
    calc_fpt_pdf_m1,
    effective_potential,
    generate_parity_target,
    mean_cdf_l1_and_ks,
    optimize_weights,
    probe_pool_envelope,
    validate_weights,
)
from .io import export_ordering_csv, import_weights_csv

__all__ = [
    "DistributionSpec",
    "LossContext",
    "OptimizationProgress",
    "OptimizationResult",
    "ParameterSpec",
    "TargetDistribution",
    "build_distribution_catalog",
    "build_target",
    "calc_exact_moments_no_stay",
    "calc_fpt_pdf_m1",
    "effective_potential",
    "export_ordering_csv",
    "generate_parity_target",
    "import_weights_csv",
    "mean_cdf_l1_and_ks",
    "optimize_weights",
    "probe_pool_envelope",
    "validate_weights",
]
