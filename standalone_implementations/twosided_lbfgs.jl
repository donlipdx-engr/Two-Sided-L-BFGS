"""
    Two-Sided L-BFGS (Standalone Julia Implementation)

Single-file safeguarded limited-memory BFGS solver using only `LinearAlgebra`.
Enforces the two-sided geometric curvature envelope:
    eps <= (y' * s) / ||s||^2
    ||y||^2 / (y' * s) <= M
with clipped Oren-Spedicato initial scaling gamma_k in [1/M, 1/eps].

References:
    [1] Don Li, "On the Condition Number Upper Bound of the L-BFGS Inverse
        Hessian Approximation Matrix with a Two-Sided Geometric
        Envelope Safeguarding Mechanism", arXiv:2607.05836 (2026).
    [2] Don Li, "Two-Sided L-BFGS: Safeguarded Quasi-Newton Optimization with
        Convergence Rates for Ill-Conditioned Problems", arXiv:2612.36017 (2026).
"""

using LinearAlgebra

struct OptimizeResult
    x::Vector{Float64}
    f::Float64
    g_norm::Float64
    iters::Int
    nfev::Int
    success::Bool
    message::String
    n_skips::Int
    last_skip::Union{Int,Nothing}
    max_kappa::Union{Float64,Nothing}
end

function _strong_wolfe_line_search(
    fun,
    x::Vector{Float64},
    f0::Float64,
    g0::Vector{Float64},
    d::Vector{Float64};
    c1::Float64 = 1e-4,
    c2::Float64 = 0.9,
    alpha_init::Float64 = 1.0,
    alpha_max::Float64 = 1e6,
    max_ls::Int = 25,
)
    dg0 = dot(g0, d)
    dg0 >= 0.0 && error("Search direction is not a descent direction.")
    nfev = 0

    function phi_dphi(a::Float64)
        fa, ga = fun(x .+ a .* d)
        nfev += 1
        return Float64(fa), Float64(dot(ga, d)), Vector{Float64}(ga)
    end

    function zoom(a_lo::Float64, f_lo::Float64, a_hi::Float64, f_hi::Float64)
        a_j = a_lo
        f_j = f_lo
        g_j = copy(g0)
        for _ in 1:max_ls
            a_j = 0.5 * (a_lo + a_hi)
            f_j, dg_j, g_j = phi_dphi(a_j)
            if (f_j > f0 + c1 * a_j * dg0) || (f_j >= f_lo)
                a_hi, f_hi = a_j, f_j
            else
                if abs(dg_j) <= -c2 * dg0
                    return a_j, f_j, g_j
                end
                if dg_j * (a_hi - a_lo) >= 0.0
                    a_hi, f_hi = a_lo, f_lo
                end
                a_lo, f_lo = a_j, f_j
            end
            abs(a_hi - a_lo) <= 1e-14 && return a_j, f_j, g_j
        end
        return a_j, f_j, g_j
    end

    a_prev, f_prev = 0.0, f0
    a_curr = alpha_init
    f_curr, dg_curr, g_curr = f0, dg0, copy(g0)

    for i in 1:max_ls
        f_curr, dg_curr, g_curr = phi_dphi(a_curr)
        if (f_curr > f0 + c1 * a_curr * dg0) || (i > 1 && f_curr >= f_prev)
            a, f, g = zoom(a_prev, f_prev, a_curr, f_curr)
            return a, f, g, nfev
        end
        if abs(dg_curr) <= -c2 * dg0
            return a_curr, f_curr, g_curr, nfev
        end
        if dg_curr >= 0.0
            a, f, g = zoom(a_curr, f_curr, a_prev, f_prev)
            return a, f, g, nfev
        end
        a_prev, f_prev = a_curr, f_curr
        a_curr = min(2.0 * a_curr, alpha_max)
    end

    return a_curr, f_curr, g_curr, nfev
end

function _two_loop_direction(
    g::Vector{Float64},
    s_hist::Vector{Vector{Float64}},
    y_hist::Vector{Vector{Float64}},
    rho_hist::Vector{Float64},
    gamma::Float64,
)
    k = length(s_hist)
    q = copy(g)
    alphas = Vector{Float64}(undef, k)

    for i in k:-1:1
        alphas[i] = rho_hist[i] * dot(s_hist[i], q)
        axpy!(-alphas[i], y_hist[i], q)
    end

    r = gamma .* q

    for i in 1:k
        beta = rho_hist[i] * dot(y_hist[i], r)
        axpy!(alphas[i] - beta, s_hist[i], r)
    end

    return -r
end

function _estimate_kappa_h(
    s_hist::Vector{Vector{Float64}},
    y_hist::Vector{Vector{Float64}},
    rho_hist::Vector{Float64},
    gamma::Float64,
)
    isempty(s_hist) && return 1.0
    cols = hcat(s_hist..., y_hist...)
    Q = Matrix(qr(cols).Q)
    r = size(Q, 2)

    H_sub = Matrix{Float64}(undef, r, r)
    for j in 1:r
        q_j = Vector{Float64}(@view Q[:, j])
        H_sub[:, j] = Q' * (-_two_loop_direction(q_j, s_hist, y_hist, rho_hist, gamma))
    end

    eigs = eigvals(Symmetric(0.5 .* (H_sub .+ H_sub')))
    lam_min = min(minimum(eigs), gamma)
    lam_max = max(maximum(eigs), gamma)
    return lam_min <= 0.0 ? Inf : lam_max / lam_min
end

"""
    minimize_two_sided_lbfgs(fun, x0; m=10, eps=1e-6, M=1e6, tol=1e-8,
                             max_iter=5000, c1=1e-4, c2=0.9, track_kappa=false)

Minimize a smooth objective `fun(x) -> (f, g)` using Two-Sided L-BFGS.
"""
function minimize_two_sided_lbfgs(
    fun,
    x0::AbstractVector{<:Real};
    m::Int = 10,
    eps::Float64 = 1e-6,
    M::Float64 = 1e6,
    tol::Float64 = 1e-8,
    max_iter::Int = 5000,
    c1::Float64 = 1e-4,
    c2::Float64 = 0.9,
    track_kappa::Bool = false,
)
    (0.0 < eps < M) || error("Require 0 < eps < M.")

    x = Vector{Float64}(x0)
    f, g = fun(x)
    f = Float64(f)
    g = Vector{Float64}(g)
    nfev = 1

    s_hist = Vector{Vector{Float64}}()
    y_hist = Vector{Vector{Float64}}()
    rho_hist = Float64[]

    gamma = 1.0
    n_skips = 0
    last_skip::Union{Int,Nothing} = nothing
    max_kappa::Union{Float64,Nothing} = track_kappa ? 1.0 : nothing

    for k in 1:max_iter
        g_norm = norm(g)
        if g_norm <= tol
            return OptimizeResult(
                x, f, g_norm, k - 1, nfev, true,
                "Converged (gradient norm <= tol).",
                n_skips, last_skip, max_kappa,
            )
        end

        d = _two_loop_direction(g, s_hist, y_hist, rho_hist, gamma)
        if dot(g, d) >= 0.0
            d = -g
        end

        alpha, f_new, g_new, ls_fev = _strong_wolfe_line_search(
            fun, x, f, g, d; c1=c1, c2=c2
        )
        nfev += ls_fev

        s = alpha .* d
        y = g_new .- g
        sy = dot(s, y)
        ss = dot(s, s)
        yy = dot(y, y)

        lower_ok = (ss > 0.0) && (sy / ss >= eps)
        upper_ok = (sy > 0.0) && (yy / sy <= M)

        if lower_ok && upper_ok
            if length(s_hist) == m
                popfirst!(s_hist)
                popfirst!(y_hist)
                popfirst!(rho_hist)
            end
            push!(s_hist, s)
            push!(y_hist, y)
            push!(rho_hist, 1.0 / sy)
            gamma = clamp(sy / yy, 1.0 / M, 1.0 / eps)
        else
            n_skips += 1
            last_skip = k
        end

        if track_kappa
            kappa_k = _estimate_kappa_h(s_hist, y_hist, rho_hist, gamma)
            if max_kappa === nothing || kappa_k > max_kappa
                max_kappa = kappa_k
            end
        end

        x = x .+ s
        f, g = f_new, g_new
    end

    g_norm = norm(g)
    return OptimizeResult(
        x, f, g_norm, max_iter, nfev, g_norm <= tol,
        "Reached max_iter.", n_skips, last_skip, max_kappa,
    )
end

# Quick smoke test when run directly: `julia two_sided_lbfgs.jl`
if abspath(PROGRAM_FILE) == @__FILE__
    function rosenbrock(x::Vector{Float64})
        f = sum(100.0 .* (x[2:end] .- x[1:end-1].^2).^2 .+ (1.0 .- x[1:end-1]).^2)
        g = zeros(length(x))
        g[1:end-1] .+= -400.0 .* x[1:end-1] .* (x[2:end] .- x[1:end-1].^2) .- 2.0 .* (1.0 .- x[1:end-1])
        g[2:end]   .+= 200.0 .* (x[2:end] .- x[1:end-1].^2)
        return f, g
    end

    x0 = fill(-1.2, 10)
    res = minimize_two_sided_lbfgs(rosenbrock, x0; m=10, eps=1e-6, M=1e6, track_kappa=true)
    println(res)
end
