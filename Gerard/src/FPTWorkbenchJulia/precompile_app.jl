using FPTWorkbench

pool = [0.35, 0.45, 0.55, 0.65]
FPTWorkbench.probe_pool_envelope(pool; n_steps=2, seed=7)
target, _, _, _, _ = FPTWorkbench.generate_parity_target(
    t -> -((t - 20.0) / 8.0)^2,
    length(pool);
    absolute_cap=100,
)
FPTWorkbench.calc_exact_moments_no_stay(pool)

pdf = zeros(Float64, length(target))
p = zeros(Float64, length(pool) + 1)
p_next = similar(p)
FPTWorkbench.calc_fpt_pdf_m1!(pdf, p, p_next, pool, 1.0 .- pool)
