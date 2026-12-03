module FPTWorkbench

using Distributions
using GLMakie
using Printf
using Random
using Statistics

# ==============================================================================
# 1. Exact O(N) Moments, Parity-Strict FPT Propagator & Effective Potential
#    Aux reflecting site m = 0 (b_0 = 1), sites m = 1..N, absorbing at N+1
# ==============================================================================
function calc_exact_moments_no_stay(b::Vector{Float64})
    N = length(b)
    tau = Vector{Float64}(undef, N + 1)
    tau[1] = 1.0
    @inbounds for m in 1:N
        bm = b[m]
        tau[m + 1] = (1.0 + (1.0 - bm) * tau[m]) / bm
    end

    T = Vector{Float64}(undef, N + 1)
    acc = 0.0
    @inbounds for m in N:-1:0
        acc += tau[m + 1]
        T[m + 1] = acc
    end

    tau2 = Vector{Float64}(undef, N + 1)
    tau2[1] = 2.0 * T[1] - 1.0
    @inbounds for m in 1:N
        bm = b[m]
        tau2[m + 1] = ((2.0 * T[m + 1] - 1.0) + (1.0 - bm) * tau2[m]) / bm
    end

    mu  = T[2]
    var = sum(@view tau2[2:(N + 1)]) - mu^2
    if !isfinite(mu) || !isfinite(var) || var <= 0.0
        return Inf, Inf
    end
    return mu, var
end

function calc_fpt_pdf_m1!(
    pdf::Vector{Float64},
    p::Vector{Float64},
    p_next::Vector{Float64},
    b::Vector{Float64},
    d::Vector{Float64},
)
    N = length(b)
    T_max = length(pdf)

    fill!(p, 0.0)
    fill!(p_next, 0.0)
    fill!(pdf, 0.0)
    p[2] = 1.0 # index 1 = aux m=0; index 2 = site m=1 (start)

    @inbounds for t in 1:T_max
        is_odd_t  = (t & 1) == 1
        start_idx = is_odd_t ? 2 : 1
        tgt_start = is_odd_t ? 1 : 2

        for idx in tgt_start:2:(N + 1)
            p_next[idx] = 0.0
        end

        if t >= N && ((N + 1 - start_idx) & 1) == 0
            val_N = p[N + 1]
            pdf[t] = val_N * b[N]
            p_next[N] += val_N * d[N]
        end

        i0 = start_idx
        if i0 == 1
            p_next[2] += p[1]
            i0 = 3
        end

        hi_src = min(N, 1 + t)
        for idx in i0:2:hi_src
            val = p[idx]
            p_next[idx + 1] += val * b[idx - 1]
            p_next[idx - 1] += val * d[idx - 1]
        end

        p, p_next = p_next, p
    end

    return pdf
end

function effective_potential(b::Vector{Float64})
    N = length(b)
    V = Vector{Float64}(undef, N + 1)
    V[1] = 0.0
    @inbounds for m in 1:N
        bm = clamp(b[m], 1e-12, 1.0 - 1e-12)
        V[m + 1] = V[m] + log((1.0 - bm) / bm)
    end
    return V
end

function mean_cdf_l1_and_ks(pdf::Vector{Float64}, tgt_cdf::Vector{Float64}, N::Int)
    T_max = length(pdf)
    cdf_val = 0.0
    l1_sum = 0.0
    ks_max = 0.0
    n_pts = 0
    @inbounds for t in N:2:T_max
        cdf_val += pdf[t]
        diff = abs(cdf_val - tgt_cdf[t])
        l1_sum += diff
        if diff > ks_max
            ks_max = diff
        end
        n_pts += 1
    end
    return l1_sum / max(n_pts, 1), ks_max, cdf_val
end

function probe_pool_envelope(b_pool::Vector{Float64}; n_steps::Int=5_000, seed::Int=42)
    rng = Xoshiro(seed)
    N = length(b_pool)

    # Greedy minimization for fast MFPT limit
    b_fast = shuffle(rng, copy(b_pool))
    mu_fast, var_fast = calc_exact_moments_no_stay(b_fast)
    for _ in 1:n_steps
        i = rand(rng, 1:N)
        j = rand(rng, 1:(N - 1)); j >= i && (j += 1)
        b_fast[i], b_fast[j] = b_fast[j], b_fast[i]
        m, v = calc_exact_moments_no_stay(b_fast)
        if m < mu_fast
            mu_fast, var_fast = m, v
        else
            b_fast[i], b_fast[j] = b_fast[j], b_fast[i]
        end
    end

    # Greedy minimization for CV floor starting from fast config
    b_cv = copy(b_fast)
    cv_min = isfinite(mu_fast) ? sqrt(var_fast) / mu_fast : 1.0
    for _ in 1:n_steps
        i = rand(rng, 1:N)
        j = rand(rng, 1:(N - 1)); j >= i && (j += 1)
        b_cv[i], b_cv[j] = b_cv[j], b_cv[i]
        m, v = calc_exact_moments_no_stay(b_cv)
        cv = isfinite(m) ? sqrt(v) / m : Inf
        if cv < cv_min
            cv_min = cv
        else
            b_cv[i], b_cv[j] = b_cv[j], b_cv[i]
        end
    end

    mu_slow, var_slow = calc_exact_moments_no_stay(sort(b_pool))
    cv_slow = isfinite(mu_slow) ? sqrt(var_slow) / mu_slow : 1.0
    return mu_fast, cv_min, mu_slow, cv_slow
end

# ==============================================================================
# 2. Strictly Log-Concave Target Distribution Families (Log-PDF for Stability)
# ==============================================================================
struct ParamSpec
    name::String
    range::Vector{Float64}
    default::Float64
    active::Bool
end

struct DistSpec
    name::String
    p1::ParamSpec
    p2::ParamSpec
    p3::ParamSpec
    logpdf_builder::Function # (p1, p2, p3, N) -> (t::Float64 -> Float64)
    autoscale::Function      # (mu_fast, cv_min, mu_slow, N) -> (p1, p2, p3)
end

const LOG_TIME_RANGE  = collect(10.0 .^ range(1.0, 4.45, length=500))   # 10 .. ~28,000
const LOG_SCALE_RANGE = collect(10.0 .^ range(0.7, 4.15, length=500))   # 5 .. ~14,000
const SHIFT_RANGE     = vcat(0.0, collect(10.0 .^ range(1.0, 4.15, length=400)))
const UNUSED_PARAM    = ParamSpec("—", [0.0, 1.0], 0.0, false)

function build_dist_catalog()
    return [
        # 1. Gamma (log-concave strictly for shape alpha >= 1)
        DistSpec(
            "Gamma (α ≥ 1)",
            ParamSpec("Shape α (≥1)", collect(range(1.0, 40.0, length=400)), 4.0, true),
            ParamSpec("Rel. Mean μ₀", LOG_TIME_RANGE, 3500.0, true),
            ParamSpec("Shift t₀", SHIFT_RANGE, 60.0, true),
            (α, μ_rel, t0, N) -> begin
                θ = μ_rel / α
                d = Gamma(α, θ)
                return t -> begin
                    x = t - t0
                    if x < 0.0
                        return -Inf
                    elseif x == 0.0
                        return α == 1.0 ? -log(θ) : -Inf
                    else
                        return logpdf(d, x)
                    end
                end
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                cv = clamp(cv_min + 0.10, 0.20, 0.85)
                α = clamp(1.0 / cv^2, 1.0, 40.0)
                μ_rel = clamp(1.5 * mu_f - N, 20.0, 25000.0)
                (α, μ_rel, Float64(N))
            end,
        ),

        # 2. Hypoexponential 2-stage (convolution of 2 exponentials: always log-concave)
        DistSpec(
            "Hypoexponential (2-Stage)",
            ParamSpec("Slow Scale β₁", LOG_TIME_RANGE, 4000.0, true),
            ParamSpec("Ratio β₂/β₁", collect(range(0.02, 1.0, length=300)), 0.35, true),
            ParamSpec("Shift t₀", SHIFT_RANGE, 60.0, true),
            (β1, r, t0, N) -> begin
                β2 = r * β1
                return t -> begin
                    x = t - t0
                    x <= 0.0 && return -Inf
                    if abs(β1 - β2) < 1e-6 * β1
                        return log(x) - 2.0 * log(β1) - x / β1
                    else
                        bmax = max(β1, β2)
                        bmin = min(β1, β2)
                        u = x * (1.0 / bmin - 1.0 / bmax)
                        # log(1 - exp(-u)) = log(-expm1(-u))
                        return -x / bmax + log(-expm1(-u)) - log(bmax - bmin)
                    end
                end
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                μ_tgt = clamp(2.2 * mu_f, N + 40.0, 22000.0)
                r = 0.30
                β1 = clamp((μ_tgt - N) / (1.0 + r), 20.0, 25000.0)
                (β1, r, Float64(N))
            end,
        ),

        # 3. Weibull (log-concave strictly for k >= 1)
        DistSpec(
            "Weibull (k ≥ 1)",
            ParamSpec("Shape k (≥1)", collect(range(1.0, 8.0, length=350)), 1.8, true),
            ParamSpec("Scale λ", LOG_TIME_RANGE, 4000.0, true),
            ParamSpec("Shift t₀", SHIFT_RANGE, 60.0, true),
            (k, λ, t0, N) -> begin
                d = Weibull(k, λ)
                return t -> begin
                    x = t - t0
                    if x < 0.0
                        return -Inf
                    elseif x == 0.0
                        return k == 1.0 ? -log(λ) : -Inf
                    else
                        return logpdf(d, x)
                    end
                end
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                k = clamp(1.0 / max(cv_min + 0.08, 0.25), 1.05, 6.0)
                λ = clamp(1.6 * mu_f - N, 20.0, 25000.0)
                (k, λ, Float64(N))
            end,
        ),

        # 4. Shifted Exponential (single-barrier Kramers limit, always log-concave)
        DistSpec(
            "Shifted Exponential",
            ParamSpec("Decay Scale β", LOG_TIME_RANGE, 5000.0, true),
            ParamSpec("Shift t₀", SHIFT_RANGE, 60.0, true),
            UNUSED_PARAM,
            (β, t0, _, N) -> begin
                return t -> t < t0 ? -Inf : -(t - t0) / β - log(β)
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                β = clamp(2.8 * mu_f, 20.0, 25000.0)
                (β, Float64(N), 0.0)
            end,
        ),

        # 5. Truncated Normal (Gaussian on t >= N, always log-concave)
        DistSpec(
            "Truncated Normal",
            ParamSpec("Location μ", LOG_TIME_RANGE, 3500.0, true),
            ParamSpec("Std Dev σ", LOG_SCALE_RANGE, 1500.0, true),
            UNUSED_PARAM,
            (μ, σ, _, N) -> begin
                d = Normal(μ, σ)
                return t -> logpdf(d, t)
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                μ = clamp(1.25 * mu_f, N + 20.0, 25000.0)
                σ = clamp(μ * max(cv_min + 0.05, 0.25), 10.0, 12000.0)
                (μ, σ, 0.0)
            end,
        ),

        # 6. Gumbel (right-skewed extreme value, always log-concave)
        DistSpec(
            "Gumbel",
            ParamSpec("Mode μ₀", LOG_TIME_RANGE, 3000.0, true),
            ParamSpec("Scale β", LOG_SCALE_RANGE, 1200.0, true),
            UNUSED_PARAM,
            (μ0, β, _, N) -> begin
                d = Gumbel(μ0, β)
                return t -> logpdf(d, t)
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                μ_tgt = clamp(1.5 * mu_f, N + 20.0, 25000.0)
                cv = clamp(cv_min + 0.08, 0.25, 0.75)
                β = clamp(cv * μ_tgt * sqrt(6.0) / π, 10.0, 12000.0)
                μ0 = clamp(μ_tgt - 0.5772156649 * β, 10.0, 25000.0)
                (μ0, β, 0.0)
            end,
        ),

        # 7. Logistic (symmetric, slightly heavier tails than Gaussian, always log-concave)
        DistSpec(
            "Logistic",
            ParamSpec("Center μ₀", LOG_TIME_RANGE, 3500.0, true),
            ParamSpec("Scale s", LOG_SCALE_RANGE, 1000.0, true),
            UNUSED_PARAM,
            (μ0, s, _, N) -> begin
                d = Logistic(μ0, s)
                return t -> logpdf(d, t)
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                μ0 = clamp(1.35 * mu_f, N + 20.0, 25000.0)
                cv = clamp(cv_min + 0.06, 0.25, 0.65)
                s = clamp(cv * μ0 * sqrt(3.0) / π, 10.0, 12000.0)
                (μ0, s, 0.0)
            end,
        ),

        # 8. Laplace (double exponential cusp, always log-concave)
        DistSpec(
            "Laplace",
            ParamSpec("Peak μ₀", LOG_TIME_RANGE, 3500.0, true),
            ParamSpec("Scale b", LOG_SCALE_RANGE, 1200.0, true),
            UNUSED_PARAM,
            (μ0, b, _, N) -> begin
                d = Laplace(μ0, b)
                return t -> logpdf(d, t)
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                μ0 = clamp(1.4 * mu_f, N + 20.0, 25000.0)
                cv = clamp(cv_min + 0.08, 0.25, 0.70)
                b = clamp(cv * μ0 / sqrt(2.0), 10.0, 12000.0)
                (μ0, b, 0.0)
            end,
        ),

        # 9. Scaled Beta on [N, N + W] (log-concave strictly for alpha, beta >= 1)
        DistSpec(
            "Scaled Beta (α, β ≥ 1)",
            ParamSpec("Shape α (≥1)", collect(range(1.0, 15.0, length=281)), 2.0, true),
            ParamSpec("Shape β (≥1)", collect(range(1.0, 15.0, length=281)), 5.0, true),
            ParamSpec("Width W", LOG_TIME_RANGE, 8000.0, true),
            (α, β, W, N) -> begin
                d = Beta(α, β)
                logW = log(W)
                t0 = Float64(N)
                return t -> begin
                    u = (t - t0) / W
                    if u < 0.0 || u > 1.0
                        return -Inf
                    elseif u == 0.0
                        return α == 1.0 ? logpdf(d, 0.0) - logW : -Inf
                    elseif u == 1.0
                        return β == 1.0 ? logpdf(d, 1.0) - logW : -Inf
                    else
                        return logpdf(d, u) - logW
                    end
                end
            end,
            (mu_f, cv_min, mu_s, N) -> begin
                α = 2.0
                β = 5.0
                mean_u = α / (α + β)
                W = clamp((1.5 * mu_f - N) / mean_u, 50.0, 25000.0)
                (α, β, W)
            end,
        ),
    ]
end

function generate_parity_target(
    logpdf_fn::Function,
    N::Int;
    mass_threshold::Float64=0.995,
    absolute_cap::Int=50_000,
)
    # Ensure parity alignment for upper bound
    cap = iseven(absolute_cap - N) ? absolute_cap : absolute_cap - 1
    ts = N:2:cap
    n_grid = length(ts)
    lp = Vector{Float64}(undef, n_grid)
    max_lp = -Inf

    @inbounds for (k, t) in enumerate(ts)
        v = Float64(logpdf_fn(Float64(t)))
        lp[k] = v
        if isfinite(v) && v > max_lp
            max_lp = v
        end
    end

    # Guard against degenerate parameter combinations (all mass outside [N, cap])
    if !isfinite(max_lp)
        T_max = N + 40
        tgt = zeros(Float64, T_max)
        tgt[N] = 1.0
        return tgt, Float64(N), 0.0, 0.0, true
    end

    w = Vector{Float64}(undef, n_grid)
    s = 0.0
    @inbounds for k in 1:n_grid
        v = isfinite(lp[k]) ? exp(lp[k] - max_lp) : 0.0
        w[k] = v
        s += v
    end
    w ./= s

    cdf = 0.0
    cutoff_k = n_grid
    @inbounds for k in 1:n_grid
        cdf += w[k]
        if cdf >= mass_threshold
            cutoff_k = k
            break
        end
    end

    cutoff_t = ts[cutoff_k]
    T_max = min(cutoff_t + 50, cap)
    if !iseven(T_max - N)
        T_max -= 1
    end
    T_max = max(T_max, N + 40)

    tgt = zeros(Float64, T_max)
    sub_sum = 0.0
    @inbounds for (k, t) in enumerate(N:2:T_max)
        val = w[k]
        tgt[t] = val
        sub_sum += val
    end
    if sub_sum > 0.0
        tgt ./= sub_sum
    end

    # Exact discrete moments on the parity-strict support
    mu = 0.0
    m2 = 0.0
    @inbounds for t in N:2:T_max
        pt = tgt[t]
        ft = Float64(t)
        mu += ft * pt
        m2 += ft * ft * pt
    end
    var = max(m2 - mu * mu, 0.0)
    sigma = sqrt(var)
    cv = mu > 0.0 ? sigma / mu : 0.0

    hit_cap = (cutoff_k == n_grid)
    return tgt, mu, sigma, cv, hit_cap
end

# ==============================================================================
# 3. Interactive GLMakie Workbench
# ==============================================================================
function launch_fpt_workbench()
    catalog = build_dist_catalog()
    dist_names = [d.name for d in catalog]
    dist_map = Dict(d.name => d for d in catalog)

    set_theme!(Theme(
        fontsize = 13,
        Axis = (
            topspinevisible = true,
            rightspinevisible = true,
            xgridcolor = (:gray, 0.22),
            ygridcolor = (:gray, 0.22),
            titlefont = :bold,
            titlesize = 14,
        ),
    ))

    fig = Figure(size = (1700, 980), backgroundcolor = :white)

    # Left: Controls | Right: 2x2 Publication-Style Visualization Grid
    ctrl = fig[1, 1] = GridLayout(valign = :top)
    plots_gl = fig[1, 2] = GridLayout()
    colsize!(fig.layout, 1, Fixed(405))
    colgap!(fig.layout, 14)

    # --------------------------------------------------------------------------
    # Shared Mutable State
    # --------------------------------------------------------------------------
    updating_ui = Ref(false)
    is_running  = Ref(false)
    stop_flag   = Ref(false)

    state_N       = Ref(60)
    state_pool    = Ref(Float64[])
    state_env     = Ref((1000.0, 0.3, 1e6, 0.99)) # (mu_fast, cv_min, mu_slow, cv_slow)
    state_tgt_pdf = Ref(Float64[])
    state_tgt_cdf = Ref(Float64[])
    state_tgt_stats = Ref((3500.0, 1500.0, 0.43, false)) # (mu, sigma, cv, hit_cap)
    state_eng_pdf = Ref(Float64[])
    state_eng_b   = Ref(Float64[])

    # --------------------------------------------------------------------------
    # Build Control Panel (Left Column)
    # --------------------------------------------------------------------------
    row = 1
    Label(ctrl[row, 1:3], "1D FPT Shape Engineering Workbench";
          fontsize = 16, font = :bold, halign = :left, color = :midnightblue, tellwidth = false)
    row += 1

    # --- Section 1: Lattice & Disorder Pool ---
    Box(ctrl[row, 1:3]; color = (:steelblue, 0.12), strokewidth = 0, cornerradius = 4)
    Label(ctrl[row, 1:3], " 1. Lattice & Disorder Pool  bᵢ ~ U(a, b)";
          fontsize = 13, font = :bold, halign = :left, tellwidth = false, padding = (4, 4, 3, 3))
    row += 1

    lbl_N = Observable("60")
    Label(ctrl[row, 1], "Sites N"; halign = :left, tellwidth = true)
    sl_N = Slider(ctrl[row, 2]; range = 10:1:100, startvalue = 60)
    Label(ctrl[row, 3], lbl_N; halign = :right, width = 62)
    row += 1

    lbl_a = Observable("0.025")
    Label(ctrl[row, 1], "Min a"; halign = :left, tellwidth = true)
    sl_a = Slider(ctrl[row, 2]; range = 0.005:0.005:0.945, startvalue = 0.025)
    Label(ctrl[row, 3], lbl_a; halign = :right, width = 62)
    row += 1

    lbl_b = Observable("0.975")
    Label(ctrl[row, 1], "Max b"; halign = :left, tellwidth = true)
    sl_b = Slider(ctrl[row, 2]; range = 0.055:0.005:0.995, startvalue = 0.975)
    Label(ctrl[row, 3], lbl_b; halign = :right, width = 62)
    row += 1

    lbl_seed = Observable("42")
    Label(ctrl[row, 1], "Seed"; halign = :left, tellwidth = true)
    sl_seed = Slider(ctrl[row, 2]; range = 1:1:999, startvalue = 42)
    Label(ctrl[row, 3], lbl_seed; halign = :right, width = 62)
    row += 1

    btn_resample = Button(ctrl[row, 1:3]; label = "Resample bᵢ Pool & Re-Probe Envelope",
                          buttoncolor = (:steelblue, 0.18), fontsize = 12)
    row += 1

    lbl_envelope = Observable("Pool Envelope: probing...")
    Label(ctrl[row, 1:3], lbl_envelope; fontsize = 11.5, halign = :left,
          color = :gray25, tellwidth = false, justification = :left)
    row += 1

    # --- Section 2: Log-Concave Target Distribution ---
    Box(ctrl[row, 1:3]; color = (:darkorange, 0.13), strokewidth = 0, cornerradius = 4)
    Label(ctrl[row, 1:3], " 2. Log-Concave Target Distribution";
          fontsize = 13, font = :bold, halign = :left, tellwidth = false, padding = (4, 4, 3, 3))
    row += 1

    menu_dist = Menu(ctrl[row, 1:3]; options = dist_names, default = dist_names[1], fontsize = 12)
    row += 1

    lbl_p1_name = Observable(catalog[1].p1.name)
    lbl_p1_val  = Observable(@sprintf("%.2f", catalog[1].p1.default))
    Label(ctrl[row, 1], lbl_p1_name; halign = :left, width = 105)
    sl_p1 = Slider(ctrl[row, 2]; range = catalog[1].p1.range, startvalue = catalog[1].p1.default)
    Label(ctrl[row, 3], lbl_p1_val; halign = :right, width = 62)
    row += 1

    lbl_p2_name = Observable(catalog[1].p2.name)
    lbl_p2_val  = Observable(@sprintf("%.1f", catalog[1].p2.default))
    Label(ctrl[row, 1], lbl_p2_name; halign = :left, width = 105)
    sl_p2 = Slider(ctrl[row, 2]; range = catalog[1].p2.range, startvalue = catalog[1].p2.default)
    Label(ctrl[row, 3], lbl_p2_val; halign = :right, width = 62)
    row += 1

    lbl_p3_name = Observable(catalog[1].p3.name)
    lbl_p3_val  = Observable(@sprintf("%.1f", catalog[1].p3.default))
    Label(ctrl[row, 1], lbl_p3_name; halign = :left, width = 105)
    sl_p3 = Slider(ctrl[row, 2]; range = catalog[1].p3.range, startvalue = catalog[1].p3.default)
    Label(ctrl[row, 3], lbl_p3_val; halign = :right, width = 62)
    row += 1

    btn_autoscale = Button(ctrl[row, 1:3]; label = "Auto-Scale Target Inside Pool Envelope",
                           buttoncolor = (:darkorange, 0.18), fontsize = 12)
    row += 1

    lbl_target_info = Observable("Target: —")
    lbl_reach_color = Observable(:forestgreen)
    lbl_reach_msg   = Observable("Checking reachability...")
    Label(ctrl[row, 1:3], lbl_target_info; fontsize = 12, font = :bold, halign = :left, tellwidth = false)
    row += 1
    Label(ctrl[row, 1:3], lbl_reach_msg; fontsize = 11.5, halign = :left,
          color = lbl_reach_color, tellwidth = false)
    row += 1

    # --- Section 3: Simulated Annealing & Live Display ---
    Box(ctrl[row, 1:3]; color = (:forestgreen, 0.12), strokewidth = 0, cornerradius = 4)
    Label(ctrl[row, 1:3], " 3. Two-Stage Simulated Annealing";
          fontsize = 13, font = :bold, halign = :left, tellwidth = false, padding = (4, 4, 3, 3))
    row += 1

    lbl_s1 = Observable("20000")
    Label(ctrl[row, 1], "Stage-1 Iter"; halign = :left)
    sl_s1 = Slider(ctrl[row, 2]; range = 0:2000:60000, startvalue = 20000)
    Label(ctrl[row, 3], lbl_s1; halign = :right, width = 62)
    row += 1

    lbl_s2 = Observable("6000")
    Label(ctrl[row, 1], "Stage-2 Iter"; halign = :left)
    sl_s2 = Slider(ctrl[row, 2]; range = 500:500:20000, startvalue = 6000)
    Label(ctrl[row, 3], lbl_s2; halign = :right, width = 62)
    row += 1

    lbl_stride = Observable("60")
    Label(ctrl[row, 1], "Draw Stride"; halign = :left)
    sl_stride = Slider(ctrl[row, 2]; range = 10:10:400, startvalue = 60)
    Label(ctrl[row, 3], lbl_stride; halign = :right, width = 62)
    row += 1

    # Display toggles row
    tog_row = ctrl[row, 1:3] = GridLayout()
    tog_cdf = Toggle(tog_row[1, 1]; active = false)
    Label(tog_row[1, 2], "Show CDF"; halign = :left, fontsize = 12)
    tog_logy = Toggle(tog_row[1, 3]; active = false)
    Label(tog_row[1, 4], "Log-Y (PDF)"; halign = :left, fontsize = 12)
    row += 1

    # Action buttons row
    btn_row = ctrl[row, 1:3] = GridLayout()
    btn_run = Button(btn_row[1, 1]; label = "▶ Optimize",
                     buttoncolor = :forestgreen, labelcolor = :white, fontsize = 13)
    btn_stop = Button(btn_row[1, 2]; label = "■ Stop",
                      buttoncolor = :crimson, labelcolor = :white, fontsize = 13)
    btn_export = Button(btn_row[1, 3]; label = "Export bᵢ",
                        buttoncolor = (:gray, 0.25), fontsize = 12)
    row += 1

    # Live Telemetry Box
    Box(ctrl[row, 1:3]; color = (:gray95, 1.0), strokecolor = :gray80, strokewidth = 1, cornerradius = 5)
    lbl_status = Observable(
        "Status: Ready — adjust parameters and press ▶ Optimize\n" *
        "Engineered: μ = — | CV = — | KS = —\n" *
        "Loss: — | Best: — | Mass = —"
    )
    Label(ctrl[row, 1:3], lbl_status; fontsize = 11.5, halign = :left,
          tellwidth = false, justification = :left, padding = (8, 8, 6, 6))

    rowgap!(ctrl, 5)
    colgap!(ctrl, 6)

    # --------------------------------------------------------------------------
    # Build 2x2 Plot Grid (Right Column)
    # --------------------------------------------------------------------------
    title_pdf  = Observable("a) Parity-Strict FPT Distribution")
    ylabel_pdf = Observable("P(t)")
    title_loss = Observable("b) Annealing Loss Trajectory")
    title_cfg  = Observable("c) Disorder Ordering bᵢ (Site i = 1..N)")
    title_pot  = Observable("d) Effective Potential Landscape V(m)")

    ax_pdf = Axis(plots_gl[1, 1]; title = title_pdf, xlabel = "Time step t (parity-strict)", ylabel = ylabel_pdf)
    ax_loss = Axis(plots_gl[1, 2]; title = title_loss, xlabel = "Optimization Step", ylabel = "Loss (log₁₀)",
                   yscale = log10)
    ax_cfg = Axis(plots_gl[2, 1]; title = title_cfg, xlabel = "Site index i", ylabel = "Right-jump prob. bᵢ")
    ax_pot = Axis(plots_gl[2, 2]; title = title_pot, xlabel = "Site m", ylabel = "V(m) = Σ ln((1 - bₖ)/bₖ)")

    # Atomic Point2f Observables (prevents any x/y length mismatch during live resizing)
    pts_tgt_poly = Observable(Point2f[(60, 0), (62, 0), (64, 0)])
    pts_tgt_line = Observable(Point2f[(60, 0), (62, 0)])
    pts_eng_line = Observable(Point2f[(60, 0), (62, 0)])
    obs_N_vline  = Observable(60.0)

    pts_loss_s1   = Observable(Point2f[(1, 1.0)])
    pts_loss_s2   = Observable(Point2f[(1, 1.0)])
    pts_loss_best = Observable(Point2f[(1, 1.0)])

    pts_b_cfg  = Observable(Point2f[(1, 0.5), (2, 0.5)])
    obs_a_band = Observable(0.025)
    obs_b_band = Observable(0.975)

    pts_pot = Observable(Point2f[(0, 0.0), (1, 0.0)])

    # Panel a) Target vs Engineered FPT
    pl_tgt_poly = poly!(ax_pdf, pts_tgt_poly; color = (:royalblue, 0.14), strokewidth = 0)
    lines!(ax_pdf, pts_tgt_line; color = :black, linewidth = 2.6, linestyle = :dash, label = "Target (Log-Concave)")
    pl_eng_line = lines!(ax_pdf, pts_eng_line; color = :crimson, linewidth = 2.2, label = "Engineered Walk")
    pl_eng_line.visible = false
    vlines!(ax_pdf, obs_N_vline; color = (:gray40, 0.65), linestyle = :dot, linewidth = 1.5, label = "Ballistic t = N")
    axislegend(ax_pdf; position = :rt, framevisible = true, backgroundcolor = (:white, 0.85), labelsize = 11)

    # Panel b) Loss History
    pl_loss_s1   = lines!(ax_loss, pts_loss_s1; color = (:darkorange, 0.85), linewidth = 1.7, label = "Stage 1 (Moments)")
    pl_loss_s2   = lines!(ax_loss, pts_loss_s2; color = (:royalblue, 0.55), linewidth = 1.3, label = "Stage 2 (CDF L₁)")
    pl_loss_best = lines!(ax_loss, pts_loss_best; color = :crimson, linewidth = 2.2, label = "Best-so-far")
    pl_loss_s1.visible   = false
    pl_loss_s2.visible   = false
    pl_loss_best.visible = false
    axislegend(ax_loss; position = :rt, framevisible = true, backgroundcolor = (:white, 0.85), labelsize = 11)

    # Panel c) Disorder Ordering b_i
    hspan!(ax_cfg, obs_a_band, obs_b_band; color = (:steelblue, 0.09))
    hlines!(ax_cfg, [0.5]; color = (:black, 0.55), linestyle = :dash, linewidth = 1.3)
    stairs!(ax_cfg, pts_b_cfg; step = :center, color = :steelblue, linewidth = 1.8)
    scatter!(ax_cfg, pts_b_cfg; color = :midnightblue, markersize = 5.5)
    ylims!(ax_cfg, 0.0, 1.0)

    # Panel d) Effective Potential Landscape
    hlines!(ax_pot, [0.0]; color = (:gray50, 0.5), linestyle = :dot, linewidth = 1.2)
    lines!(ax_pot, pts_pot; color = :teal, linewidth = 2.2)

    rowgap!(plots_gl, 12)
    colgap!(plots_gl, 12)

    # --------------------------------------------------------------------------
    # Helper Functions for Updating Plots & State
    # --------------------------------------------------------------------------
    function refresh_pdf_panel!(; show_eng::Bool = pl_eng_line.visible[])
        N = state_N[]
        tgt_pdf = state_tgt_pdf[]
        tgt_cdf = state_tgt_cdf[]
        isempty(tgt_pdf) && return

        T_max = length(tgt_pdf)
        vt = collect(N:2:T_max)
        show_cdf = tog_cdf.active[]
        use_logy = tog_logy.active[] && !show_cdf

        y_tgt = show_cdf ? tgt_cdf[vt] : tgt_pdf[vt]
        has_eng = show_eng && length(state_eng_pdf[]) == T_max
        y_eng = if has_eng
            show_cdf ? cumsum(state_eng_pdf[])[vt] : state_eng_pdf[][vt]
        else
            Float64[]
        end

        if use_logy
            pl_tgt_poly.visible = false
            pts_tgt_line[] = Point2f.(vt, max.(y_tgt, 1e-12))
            if has_eng
                pts_eng_line[] = Point2f.(vt, max.(y_eng, 1e-12))
                pl_eng_line.visible = true
            else
                pl_eng_line.visible = false
            end
            ax_pdf.yscale = log10
            ylabel_pdf[] = "P(t) (log₁₀)"
        else
            ax_pdf.yscale = identity
            pts_tgt_line[] = Point2f.(vt, y_tgt)
            if !show_cdf
                poly_pts = Vector{Point2f}(undef, length(vt) + 2)
                poly_pts[1] = Point2f(vt[1], 0.0)
                @inbounds for k in eachindex(vt)
                    poly_pts[k + 1] = Point2f(vt[k], y_tgt[k])
                end
                poly_pts[end] = Point2f(vt[end], 0.0)
                pts_tgt_poly[] = poly_pts
                pl_tgt_poly.visible = true
            else
                pl_tgt_poly.visible = false
            end
            if has_eng
                pts_eng_line[] = Point2f.(vt, y_eng)
                pl_eng_line.visible = true
            else
                pl_eng_line.visible = false
            end
            ylabel_pdf[] = show_cdf ? "CDF  F(t)" : "P(t)"
        end

        obs_N_vline[] = Float64(N)
        mu_t, _, cv_t, _ = state_tgt_stats[]
        dname = menu_dist.selection[]
        title_pdf[] = @sprintf("a) %s  |  Target μ = %.1f, CV = %.3f", dname, mu_t, cv_t)
        autolimits!(ax_pdf)
    end

    function refresh_cfg_and_pot!(b_vec::Vector{Float64}, label_suffix::String)
        N = length(b_vec)
        pts_b_cfg[] = Point2f.(1:N, b_vec)
        xlims!(ax_cfg, 0.5, N + 0.5)
        ylims!(ax_cfg, 0.0, 1.0)
        title_cfg[] = "c) Disorder Ordering bᵢ — $label_suffix"

        V = effective_potential(b_vec)
        pts_pot[] = Point2f.(0:N, V)
        xlims!(ax_pot, 0.0, Float64(N))
        autolimits!(ax_pot)
    end

    function update_reachability_label!()
        mu_f, cv_min, mu_s, cv_s = state_env[]
        mu_t, sig_t, cv_t, hit_cap = state_tgt_stats[]
        T_max = length(state_tgt_pdf[])

        lbl_target_info[] = @sprintf("Target: μ = %.1f | σ = %.1f | CV = %.3f | T_max = %d",
                                     mu_t, sig_t, cv_t, T_max)

        msgs = String[]
        if mu_t < mu_f * 0.98
            push!(msgs, @sprintf("μ < μ_fast (%.0f)", mu_f))
        elseif isfinite(mu_s) && mu_t > mu_s * 1.02
            push!(msgs, @sprintf("μ > μ_slow (%.2e)", mu_s))
        end
        if cv_t < cv_min - 0.01
            push!(msgs, @sprintf("CV < CV_min (%.3f)", cv_min))
        elseif cv_t > 0.995
            push!(msgs, "CV ≈ 1 (near exponential ceiling)")
        end
        if hit_cap
            push!(msgs, "Tail truncated at T_max cap")
        end

        if isempty(msgs)
            lbl_reach_msg[] = "✓ Target (μ, CV) lies inside the pool's reachable cone"
            lbl_reach_color[] = :forestgreen
        else
            lbl_reach_msg[] = "⚠ Caution: " * join(msgs, "; ")
            lbl_reach_color[] = :darkorange3
        end
    end

    function rebuild_target!()
        N = state_N[]
        spec = dist_map[menu_dist.selection[]]
        p1 = Float64(sl_p1.value[])
        p2 = Float64(sl_p2.value[])
        p3 = Float64(sl_p3.value[])

        lbl_p1_val[] = spec.p1.active ? (p1 >= 100 ? @sprintf("%.0f", p1) : @sprintf("%.2f", p1)) : "—"
        lbl_p2_val[] = spec.p2.active ? (p2 >= 100 ? @sprintf("%.0f", p2) : @sprintf("%.2f", p2)) : "—"
        lbl_p3_val[] = spec.p3.active ? (p3 >= 100 ? @sprintf("%.0f", p3) : @sprintf("%.2f", p3)) : "—"

        logpdf_fn = spec.logpdf_builder(p1, p2, p3, N)
        tgt_pdf, mu_t, sig_t, cv_t, hit_cap = generate_parity_target(logpdf_fn, N)

        state_tgt_pdf[] = tgt_pdf
        state_tgt_cdf[] = cumsum(tgt_pdf)
        state_tgt_stats[] = (mu_t, sig_t, cv_t, hit_cap)

        update_reachability_label!()
        refresh_pdf_panel!(show_eng = false)
    end

    function rebuild_pool!()
        N = Int(round(sl_N.value[]))
        a = Float64(sl_a.value[])
        b = Float64(sl_b.value[])
        if b <= a + 0.01
            b = min(0.995, a + 0.01)
        end
        seed = Int(round(sl_seed.value[]))

        state_N[] = N
        lbl_N[] = string(N)
        lbl_a[] = @sprintf("%.3f", a)
        lbl_b[] = @sprintf("%.3f", b)
        lbl_seed[] = string(seed)
        obs_a_band[] = a
        obs_b_band[] = b

        rng = Xoshiro(seed)
        pool = rand(rng, N) .* (b - a) .+ a
        state_pool[] = pool
        state_eng_b[] = copy(pool)

        mu_f, cv_min, mu_s, cv_s = probe_pool_envelope(pool; n_steps = 5_000, seed = seed)
        state_env[] = (mu_f, cv_min, mu_s, cv_s)

        slow_str = isfinite(mu_s) ? @sprintf("%.2e", mu_s) : "∞"
        lbl_envelope[] = @sprintf("Envelope -> Fast: μ = %.1f (CV_min = %.3f) | Slow: μ = %s (CV = %.3f)",
                                  mu_f, cv_min, slow_str, cv_s)

        refresh_cfg_and_pot!(pool, "Initial Pool")
        rebuild_target!()
    end

    function apply_distribution_spec!(spec::DistSpec; do_autoscale::Bool = false)
        updating_ui[] = true
        try
            lbl_p1_name[] = spec.p1.name
            lbl_p2_name[] = spec.p2.name
            lbl_p3_name[] = spec.p3.name

            sl_p1.range[] = spec.p1.range
            sl_p2.range[] = spec.p2.range
            sl_p3.range[] = spec.p3.range

            if do_autoscale
                mu_f, cv_min, mu_s, _ = state_env[]
                v1, v2, v3 = spec.autoscale(mu_f, cv_min, mu_s, state_N[])
            else
                v1, v2, v3 = spec.p1.default, spec.p2.default, spec.p3.default
            end

            set_close_to!(sl_p1, v1)
            set_close_to!(sl_p2, v2)
            set_close_to!(sl_p3, v3)
        finally
            updating_ui[] = false
        end
        rebuild_target!()
    end

    # --------------------------------------------------------------------------
    # Wire Control Callbacks
    # --------------------------------------------------------------------------
    on(sl_N.value)    do _; updating_ui[] || is_running[] || rebuild_pool!(); end
    on(sl_seed.value) do _; updating_ui[] || is_running[] || rebuild_pool!(); end

    on(sl_a.value) do val
        (updating_ui[] || is_running[]) && return
        if val >= sl_b.value[] - 0.01
            updating_ui[] = true
            set_close_to!(sl_b, min(0.995, val + 0.015))
            updating_ui[] = false
        end
        rebuild_pool!()
    end

    on(sl_b.value) do val
        (updating_ui[] || is_running[]) && return
        if val <= sl_a.value[] + 0.01
            updating_ui[] = true
            set_close_to!(sl_a, max(0.005, val - 0.015))
            updating_ui[] = false
        end
        rebuild_pool!()
    end

    on(btn_resample.clicks) do _
        is_running[] && return
        updating_ui[] = true
        set_close_to!(sl_seed, mod1(Int(round(sl_seed.value[])) + 1, 999))
        updating_ui[] = false
        rebuild_pool!()
    end

    on(menu_dist.selection) do name
        is_running[] && return
        apply_distribution_spec!(dist_map[name]; do_autoscale = true)
    end

    on(sl_p1.value) do _; updating_ui[] || is_running[] || rebuild_target!(); end
    on(sl_p2.value) do _; updating_ui[] || is_running[] || rebuild_target!(); end
    on(sl_p3.value) do _; updating_ui[] || is_running[] || rebuild_target!(); end

    on(btn_autoscale.clicks) do _
        is_running[] && return
        apply_distribution_spec!(dist_map[menu_dist.selection[]]; do_autoscale = true)
    end

    on(sl_s1.value)     do v; lbl_s1[] = string(Int(round(v))); end
    on(sl_s2.value)     do v; lbl_s2[] = string(Int(round(v))); end
    on(sl_stride.value) do v; lbl_stride[] = string(Int(round(v))); end

    on(tog_cdf.active)  do _; refresh_pdf_panel!(); end
    on(tog_logy.active) do _; refresh_pdf_panel!(); end

    on(btn_stop.clicks) do _
        if is_running[]
            stop_flag[] = true
        end
    end

    on(btn_export.clicks) do _
        b_vec = state_eng_b[]
        isempty(b_vec) && return
        fname = @sprintf("engineered_b_N%d_seed%d.csv", length(b_vec), Int(round(sl_seed.value[])))
        open(fname, "w") do io
            println(io, "site_i,b_i")
            for (i, val) in enumerate(b_vec)
                @printf(io, "%d,%.10f\n", i, val)
            end
        end
        println("\n[Exported] Saved ", fname)
        println("b_best = ", round.(b_vec, digits = 6))
        lbl_status[] = lbl_status[] * "\nSaved -> " * fname
    end

    # --------------------------------------------------------------------------
    # Live Two-Stage Simulated Annealing Runner (Non-Blocking @async)
    # --------------------------------------------------------------------------
    on(btn_run.clicks) do _
        is_running[] && return
        is_running[] = true
        stop_flag[]  = false

        # Snapshot current parameters so the optimization is immutable & clean
        N        = state_N[]
        b_pool   = copy(state_pool[])
        tgt_pdf  = copy(state_tgt_pdf[])
        tgt_cdf  = copy(state_tgt_cdf[])
        mu_tgt, _, cv_tgt, _ = state_tgt_stats[]
        s1_iters = Int(round(sl_s1.value[]))
        s2_iters = Int(round(sl_s2.value[]))
        stride   = Int(round(sl_stride.value[]))
        seed     = Int(round(sl_seed.value[]))
        T_max    = length(tgt_pdf)

        @async begin
            t_start = time()
            try
                rng = Xoshiro(seed + 10_000)

                p_buf     = Vector{Float64}(undef, N + 1)
                pnext_buf = Vector{Float64}(undef, N + 1)
                pdf_curr  = Vector{Float64}(undef, T_max)
                pdf_prop  = Vector{Float64}(undef, T_max)

                b_curr = shuffle(rng, copy(b_pool))
                b_best = copy(b_curr)

                s1_pts   = Point2f[]
                s2_pts   = Point2f[]
                best_pts = Point2f[]

                pl_loss_s1.visible   = false
                pl_loss_s2.visible   = false
                pl_loss_best.visible = false

                # --------------------------------------------------------------
                # STAGE 1: Fast O(N) Moment Pre-Annealing
                # --------------------------------------------------------------
                function moment_loss(bv::Vector{Float64})
                    m, v = calc_exact_moments_no_stay(bv)
                    !isfinite(m) && return 1e6
                    cv = sqrt(v) / m
                    return (log(m / mu_tgt))^2 + 2.0 * (cv - cv_tgt)^2
                end

                if s1_iters > 0
                    l_curr = moment_loss(b_curr)
                    l_best = l_curr
                    T0, T1 = 1.0, 1e-5
                    cool = (T1 / T0)^(1.0 / s1_iters)
                    Temp = T0
                    s1_draw = max(1, s1_iters ÷ 35)

                    for iter in 1:s1_iters
                        stop_flag[] && break
                        i = rand(rng, 1:N)
                        j = rand(rng, 1:(N - 1)); j >= i && (j += 1)
                        b_curr[i], b_curr[j] = b_curr[j], b_curr[i]

                        l_new = moment_loss(b_curr)
                        dL = l_new - l_curr
                        if dL <= 0.0 || rand(rng) < exp(-dL / Temp)
                            l_curr = l_new
                            if l_curr < l_best
                                l_best = l_curr
                                copyto!(b_best, b_curr)
                            end
                        else
                            b_curr[i], b_curr[j] = b_curr[j], b_curr[i]
                        end
                        Temp *= cool

                        if iter % s1_draw == 0 || iter == s1_iters
                            push!(s1_pts, Point2f(iter, max(l_curr, 1e-12)))
                            d_tmp = 1.0 .- b_best
                            calc_fpt_pdf_m1!(pdf_curr, p_buf, pnext_buf, b_best, d_tmp)
                            l1_now, ks_now, mass_now = mean_cdf_l1_and_ks(pdf_curr, tgt_cdf, N)
                            m_eng, v_eng = calc_exact_moments_no_stay(b_best)
                            cv_eng = isfinite(m_eng) ? sqrt(v_eng) / m_eng : NaN

                            state_eng_pdf[] = copy(pdf_curr)
                            state_eng_b[]   = copy(b_best)

                            pts_loss_s1[] = copy(s1_pts)
                            pl_loss_s1.visible = true
                            autolimits!(ax_loss)

                            refresh_pdf_panel!(show_eng = true)
                            refresh_cfg_and_pot!(b_best, "Stage 1 ($iter/$s1_iters)")
                            lbl_status[] = @sprintf(
                            "Status: Stage 1 (Moments)  iter %d/%d | T=%.1e\nEngineered: μ=%.1f | CV=%.3f | KS=%.4f\nMoment Loss=%.3e | CDF L1=%.4f | Mass=%.4f",
                            iter, s1_iters, Temp, m_eng, cv_eng, ks_now, l_best, l1_now, mass_now
)
                            yield()
                        end
                    end
                end

                # --------------------------------------------------------------
                # STAGE 2: Exact Parity-Strict Full-CDF L1 Annealing
                # --------------------------------------------------------------
                copyto!(b_curr, b_best)
                d_curr = 1.0 .- b_curr
                calc_fpt_pdf_m1!(pdf_curr, p_buf, pnext_buf, b_curr, d_curr)
                loss_curr, ks_curr, mass_curr = mean_cdf_l1_and_ks(pdf_curr, tgt_cdf, N)

                pdf_best  = copy(pdf_curr)
                loss_best = loss_curr
                ks_best   = ks_curr
                mass_best = mass_curr

                T_start = max(0.35 * loss_curr, 5e-3)
                T_end   = 1e-6
                cool2   = (T_end / T_start)^(1.0 / s2_iters)
                Temp2   = T_start
                accepted = 0
                step_offset = s1_iters

                for iter in 1:s2_iters
                    stop_flag[] && break

                    # 75% global Kawasaki swap, 25% local adjacent swap
                    if rand(rng) < 0.75
                        i = rand(rng, 1:N)
                        j = rand(rng, 1:(N - 1)); j >= i && (j += 1)
                    else
                        i = rand(rng, 1:(N - 1))
                        j = i + 1
                    end

                    b_curr[i], b_curr[j] = b_curr[j], b_curr[i]
                    d_curr[i], d_curr[j] = d_curr[j], d_curr[i]

                    calc_fpt_pdf_m1!(pdf_prop, p_buf, pnext_buf, b_curr, d_curr)
                    loss_prop, ks_prop, mass_prop = mean_cdf_l1_and_ks(pdf_prop, tgt_cdf, N)
                    dL = loss_prop - loss_curr

                    if dL <= 0.0 || rand(rng) < exp(-dL / Temp2)
                        loss_curr = loss_prop
                        ks_curr   = ks_prop
                        mass_curr = mass_prop
                        pdf_curr, pdf_prop = pdf_prop, pdf_curr
                        accepted += 1
                        if loss_curr < loss_best
                            loss_best = loss_curr
                            ks_best   = ks_curr
                            mass_best = mass_curr
                            copyto!(b_best, b_curr)
                            copyto!(pdf_best, pdf_curr)
                        end
                    else
                        b_curr[i], b_curr[j] = b_curr[j], b_curr[i]
                        d_curr[i], d_curr[j] = d_curr[j], d_curr[i]
                    end

                    x_step = Float64(step_offset + iter)
                    push!(s2_pts, Point2f(x_step, max(loss_curr, 1e-12)))
                    push!(best_pts, Point2f(x_step, max(loss_best, 1e-12)))
                    Temp2 *= cool2

                    if iter % stride == 0 || iter == s2_iters
                        m_eng, v_eng = calc_exact_moments_no_stay(b_curr)
                        cv_eng = isfinite(m_eng) ? sqrt(v_eng) / m_eng : NaN

                        state_eng_pdf[] = copy(pdf_curr)
                        state_eng_b[]   = copy(b_curr)

                        pts_loss_s2[]   = copy(s2_pts)
                        pts_loss_best[] = copy(best_pts)
                        pl_loss_s2.visible   = true
                        pl_loss_best.visible = true
                        autolimits!(ax_loss)

                        refresh_pdf_panel!(show_eng = true)
                        refresh_cfg_and_pot!(b_curr, "Stage 2 ($iter/$s2_iters)")
                        lbl_status[] = @sprintf(
                            "Status: Stage 2 (CDF L₁)  iter %d/%d | T=%.1e | Acc=%.1f%%\nCurrent: μ=%.1f | CV=%.3f | KS=%.4f (Best=%.4f)\nCDF L1=%.4e | Best=%.4e | Mass=%.4f | %.1fs",
                            iter, s2_iters, Temp2, 100.0 * accepted / iter,
                            m_eng, cv_eng, ks_curr, ks_best,
                            loss_curr, loss_best, mass_curr, time() - t_start
                        )
                        yield()
                    end
                end

                # --------------------------------------------------------------
                # Lock Onto Final Best Achieved Configuration
                # --------------------------------------------------------------
                m_fin, v_fin = calc_exact_moments_no_stay(b_best)
                cv_fin = isfinite(m_fin) ? sqrt(v_fin) / m_fin : NaN
                state_eng_pdf[] = copy(pdf_best)
                state_eng_b[]   = copy(b_best)

                if !isempty(s2_pts)
                    pts_loss_s2[]   = copy(s2_pts)
                    pts_loss_best[] = copy(best_pts)
                    pl_loss_s2.visible   = true
                    pl_loss_best.visible = true
                    autolimits!(ax_loss)
                end

                tag = stop_flag[] ? "Stopped (Best Found)" : "Final Optimal Config"
                refresh_pdf_panel!(show_eng = true)
                refresh_cfg_and_pot!(b_best, tag)

                elapsed = time() - t_start
               lbl_status[] = @sprintf(
                    "Status: %s (%.1fs)\nFinal: μ=%.1f (tgt %.1f) | CV=%.3f (tgt %.3f) | KS=%.4f\nBest CDF L1 = %.4e | Captured Mass = %.4f",
                    tag, elapsed, m_fin, mu_tgt, cv_fin, cv_tgt, ks_best, loss_best, mass_best
                )
            catch err
                @error "Annealing runner failed" exception = (err, catch_backtrace())
                lbl_status[] = "Error: $(sprint(showerror, err)) (see REPL)"
            finally
                is_running[] = false
                stop_flag[]  = false
            end
        end
    end

    # Initial population
    rebuild_pool!()
    apply_distribution_spec!(catalog[1]; do_autoscale = true)

    return fig
end


function julia_main()::Cint
    try
        fig = launch_fpt_workbench()
        screen = display(fig)
        wait(screen)
        return Cint(0)
    catch err
        @error "FPT workbench failed" exception = (err, catch_backtrace())
        return Cint(1)
    end
end

end # module