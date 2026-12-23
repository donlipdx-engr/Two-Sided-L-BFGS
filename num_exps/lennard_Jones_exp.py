import time
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. 3D Lennard-Jones Molecular Cluster Potential
# =============================================================================
class LennardJones3D:
    """
    Reduced 3D Lennard-Jones potential for N_a atoms:
        f(x) = 4 * sum_{1 <= i < j <= N_a} (r_ij^{-12} - r_ij^{-6}),
    where r_ij = ||r_i - r_j||_2 and x = (r_1, ..., r_{N_a}) in R^{3 N_a}.
    """
    def __init__(self, n_atoms: int):
        self.n_atoms = n_atoms
        self.n = 3 * n_atoms

    def random_init(self, seed: int = 0, min_sep: float = 0.72) -> np.ndarray:
        """
        Generate a jittered random cluster inside a cubic box of side length
        2.5 * N_a^{1/3}, enforcing a tighter minimum separation (0.72) so atoms
        genuinely experience strong r^{-12} steric repulsion early on without
        overflowing float64 at k = 0.
        """
        rng = np.random.default_rng(seed)
        box = 2.5 * (self.n_atoms ** (1.0 / 3.0))
        coords = []
        attempts = 0
        while len(coords) < self.n_atoms:
            cand = rng.uniform(-0.5 * box, 0.5 * box, size=3)
            if all(np.linalg.norm(cand - c) >= min_sep for c in coords):
                coords.append(cand)
            attempts += 1
            if attempts > 50000:
                box *= 1.1
                attempts = 0
        return np.asarray(coords, dtype=np.float64).ravel()

    def energy_and_grad(self, x: np.ndarray):
        r = x.reshape(self.n_atoms, 3)
        diff = r[:, np.newaxis, :] - r[np.newaxis, :, :]
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, np.inf)

        inv_r2 = 1.0 / r2
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        inv_r12 = inv_r6 * inv_r6

        f_val = 2.0 * float(np.sum(inv_r12 - inv_r6))
        coeff = 24.0 * inv_r2 * (inv_r6 - 2.0 * inv_r12)
        grad = np.sum(coeff[:, :, np.newaxis] * diff, axis=1).ravel()

        if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
            return np.inf, np.full_like(x, np.nan)
        return f_val, grad


def verify_gradient(prob: LennardJones3D, seed: int = 0, eps: float = 1e-6):
    x = prob.random_init(seed=seed, min_sep=0.95)
    _, g_ana = prob.energy_and_grad(x)
    rng = np.random.default_rng(seed)
    idx = rng.choice(prob.n, size=min(10, prob.n), replace=False)
    max_err = 0.0
    for i in idx:
        e = np.zeros_like(x)
        e[i] = eps
        fp, _ = prob.energy_and_grad(x + e)
        fm, _ = prob.energy_and_grad(x - e)
        g_fd = (fp - fm) / (2.0 * eps)
        max_err = max(max_err, abs(g_ana[i] - g_fd) / max(1.0, abs(g_ana[i])))
    print(f"[Grad Check N_a={prob.n_atoms}] max relative error = {max_err:.3e}")


# =============================================================================
# 2. Strong Wolfe Line Search (Nocedal & Wright Alg. 3.5 / 3.6)
# =============================================================================
def strong_wolfe_line_search(
    func, x, f0, g0, p, c1=1e-4, c2=0.99, alpha_init=1.0, alpha_max=1e4, max_evals=50
):
    dg0 = float(np.dot(g0, p))
    if dg0 >= 0.0 or not np.isfinite(dg0):
        return 0.0, f0, g0, 0, True

    evals = 0

    def zoom(a_lo, a_hi, f_lo, dg_lo):
        nonlocal evals
        while evals < max_evals:
            a_j = 0.5 * (a_lo + a_hi)
            f_j, g_j = func(x + a_j * p)
            evals += 1
            if (not np.isfinite(f_j)) or (f_j > f0 + c1 * a_j * dg0) or (f_j >= f_lo):
                a_hi = a_j
            else:
                dg_j = float(np.dot(g_j, p))
                if abs(dg_j) <= -c2 * dg0:
                    return a_j, f_j, g_j, False
                if dg_j * (a_hi - a_lo) >= 0.0:
                    a_hi = a_lo
                a_lo, f_lo, dg_lo = a_j, f_j, dg_j
        f_j, g_j = func(x + a_lo * p)
        return a_lo, f_j, g_j, True

    a_prev, f_prev, dg_prev = 0.0, f0, dg0
    a_curr = alpha_init
    i = 1
    while evals < max_evals:
        f_curr, g_curr = func(x + a_curr * p)
        evals += 1
        if (not np.isfinite(f_curr)) or (f_curr > f0 + c1 * a_curr * dg0) or (f_curr >= f_prev and i > 1):
            a_opt, f_opt, g_opt, stag = zoom(a_prev, a_curr, f_prev, dg_prev)
            return a_opt, f_opt, g_opt, evals, stag or (a_opt <= 1e-14)
        dg_curr = float(np.dot(g_curr, p))
        if abs(dg_curr) <= -c2 * dg0:
            return a_curr, f_curr, g_curr, evals, (a_curr <= 1e-14)
        if dg_curr >= 0.0:
            a_opt, f_opt, g_opt, stag = zoom(a_curr, a_prev, f_curr, dg_curr)
            return a_opt, f_opt, g_opt, evals, stag or (a_opt <= 1e-14)
        a_prev, f_prev, dg_prev = a_curr, f_curr, dg_curr
        a_curr = min(2.0 * a_curr, alpha_max)
        i += 1

    f_curr, g_curr = func(x + a_curr * p)
    return a_curr, f_curr, g_curr, evals, True


# =============================================================================
# 3. Two-Loop Recursion + Exact O(m^3) Condition Number kappa_2(H_{k+1})
# =============================================================================
def two_loop_recursion(g, S, Y, gamma):
    q = g.copy()
    d = len(S)
    rhos = [1.0 / np.dot(Y[i], S[i]) for i in range(d)]
    alphas = np.zeros(d)
    for i in range(d - 1, -1, -1):
        alphas[i] = rhos[i] * np.dot(S[i], q)
        q -= alphas[i] * Y[i]
    r = gamma * q
    for i in range(d):
        beta = rhos[i] * np.dot(Y[i], r)
        r += S[i] * (alphas[i] - beta)
    return r


def lbfgs_condition_number(S, Y, gamma):
    d = len(S)
    if d == 0:
        return 1.0
    A = np.column_stack(S + Y)
    Q, _ = np.linalg.qr(A, mode="reduced")
    r_dim = Q.shape[1]
    H_sub = np.empty((r_dim, r_dim))
    for j in range(r_dim):
        H_sub[:, j] = Q.T @ two_loop_recursion(Q[:, j], S, Y, gamma)
    H_sub = 0.5 * (H_sub + H_sub.T)
    eigs_sub = np.linalg.eigvalsh(H_sub)
    lam_min = min(float(eigs_sub[0]), float(gamma))
    lam_max = max(float(eigs_sub[-1]), float(gamma))
    if lam_min <= 0.0:
        return float("inf")
    return lam_max / lam_min


# =============================================================================
# 4. Solvers: L-BFGS (OS), L-BFGS (LF), Two-Sided L-BFGS, and HZ-CG
# =============================================================================
def run_lbfgs(
    prob, x0, variant="two_sided", m=10, eps=1e-6, M=1e6,
    tol=1e-8, max_iter=5000, c1=1e-4, c2=0.99, max_ls=50, compute_kappa=True
):
    x = x0.copy()
    f, g = prob.energy_and_grad(x)
    g0_norm = np.linalg.norm(g)
    stop_tol = tol * max(1.0, g0_norm)

    S, Y = [], []
    gamma = 1.0
    n_stag = 0
    total_evals = 1
    n_skips = 0
    last_skip = -1
    max_kappa = 1.0
    min_r_low = np.inf
    max_r_up = 0.0
    t0 = time.perf_counter()

    for k in range(max_iter):
        if np.linalg.norm(g) <= stop_tol:
            break

        p = -two_loop_recursion(g, S, Y, gamma)
        alpha, f_new, g_new, ls_evals, stag = strong_wolfe_line_search(
            prob.energy_and_grad, x, f, g, p, c1=c1, c2=c2, max_evals=max_ls
        )
        total_evals += ls_evals
        if stag:
            n_stag += 1
        if alpha <= 0.0 or not np.isfinite(f_new):
            continue

        s = alpha * p
        y = g_new - g
        s_norm2 = float(np.dot(s, s))
        y_norm2 = float(np.dot(y, y))
        sy = float(np.dot(s, y))

        if sy > 0.0 and s_norm2 > 0.0:
            r_low = sy / s_norm2
            r_up = y_norm2 / sy
            min_r_low = min(min_r_low, r_low)
            max_r_up = max(max_r_up, r_up)
        else:
            r_low, r_up = -np.inf, np.inf

        accept = False
        if variant == "os":
            accept = sy > 1e-16
        elif variant == "lf":
            g_norm = np.linalg.norm(g)
            accept = (s_norm2 > 0.0) and (r_low >= eps * g_norm)
        elif variant == "two_sided":
            accept = (sy > 0.0) and (s_norm2 > 0.0) and (r_low >= eps) and (r_up <= M)

        if accept:
            if len(S) == m:
                S.pop(0)
                Y.pop(0)
            S.append(s)
            Y.append(y)
            gamma_raw = sy / max(y_norm2, 1e-30)
            if variant == "two_sided":
                gamma = float(np.clip(gamma_raw, 1.0 / M, 1.0 / eps))
            else:
                gamma = max(gamma_raw, 1e-16)
        else:
            n_skips += 1
            last_skip = k

        if compute_kappa:
            max_kappa = max(max_kappa, lbfgs_condition_number(S, Y, gamma))

        x, f, g = x + s, f_new, g_new

    elapsed = time.perf_counter() - t0
    skip_pct = 100.0 * n_skips / max(1, k)
    return {
        "time": elapsed,
        "iters": k,
        "evals": total_evals,
        "n_stag": n_stag,
        "max_kappa": max_kappa if compute_kappa else np.nan,
        "min_r_low": min_r_low,
        "max_r_up": max_r_up,
        "skip_pct": skip_pct,
        "last_skip": last_skip,
        "final_grad": float(np.linalg.norm(g)),
        "final_f": f,
    }


def run_hzcg(prob, x0, tol=1e-8, max_iter=5000, c1=1e-4, c2=0.99, max_ls=50):
    x = x0.copy()
    f, g = prob.energy_and_grad(x)
    g0_norm = np.linalg.norm(g)
    stop_tol = tol * max(1.0, g0_norm)
    d = -g.copy()
    n_stag = 0
    total_evals = 1
    eta = 0.01
    t0 = time.perf_counter()

    for k in range(max_iter):
        if np.linalg.norm(g) <= stop_tol:
            break

        alpha, f_new, g_new, ls_evals, stag = strong_wolfe_line_search(
            prob.energy_and_grad, x, f, g, d, c1=c1, c2=c2, max_evals=max_ls
        )
        total_evals += ls_evals
        if stag:
            n_stag += 1
        if alpha <= 0.0 or not np.isfinite(f_new):
            d = -g.copy()
            continue

        y = g_new - g
        dy = float(np.dot(d, y))
        if abs(dy) > 1e-20:
            y_norm2 = float(np.dot(y, y))
            beta_n = float(np.dot(y - 2.0 * d * (y_norm2 / dy), g_new) / dy)
            d_norm = np.linalg.norm(d)
            g_norm = np.linalg.norm(g)
            eta_k = -1.0 / (d_norm * min(eta, g_norm)) if d_norm * g_norm > 0 else -np.inf
            beta_k = max(beta_n, eta_k)
        else:
            beta_k = 0.0

        x, f, g = x + alpha * d, f_new, g_new
        d = -g + beta_k * d

    elapsed = time.perf_counter() - t0
    return {
        "time": elapsed,
        "iters": k,
        "evals": total_evals,
        "n_stag": n_stag,
        "max_kappa": np.nan,
        "min_r_low": np.nan,
        "max_r_up": np.nan,
        "skip_pct": 0.0,
        "last_skip": -1,
        "final_grad": float(np.linalg.norm(g)),
        "final_f": f,
    }


# =============================================================================
# 5. Benchmark Runner & Matplotlib Plots
# =============================================================================
def main():
    cluster_sizes = [13, 25, 38, 55]
    seeds = [0, 1, 2, 3, 4]
    methods = [
        ("L-BFGS (OS)", "os"),
        ("L-BFGS (LF)", "lf"),
        ("HZ-CG", "hzcg"),
        ("Two-Sided L-BFGS", "two_sided"),
    ]

    results = {name: {"time": [], "kappa": [], "iters": [], "stag": [], "skip": []} for name, _ in methods}

    for N_a in cluster_sizes:
        prob = LennardJones3D(n_atoms=N_a)
        if N_a == cluster_sizes[0]:
            verify_gradient(prob, seed=0)

        print(f"\n=== 3D Lennard-Jones N_a={N_a} (n={prob.n}, avg over {len(seeds)} seeds) ===")
        for name, key in methods:
            runs = []
            for s in seeds:
                x0 = prob.random_init(seed=s, min_sep=0.72)
                if key == "hzcg":
                    runs.append(run_hzcg(prob, x0))
                else:
                    runs.append(run_lbfgs(prob, x0, variant=key, m=10, eps=1e-6, M=1e6))

            avg_time = float(np.mean([r["time"] for r in runs]))
            avg_iters = float(np.mean([r["iters"] for r in runs]))
            avg_f = float(np.mean([r["final_f"] for r in runs]))
            avg_stag = float(np.mean([r["n_stag"] for r in runs]))
            avg_skip = float(np.mean([r["skip_pct"] for r in runs]))
            kappas = [r["max_kappa"] for r in runs if np.isfinite(r["max_kappa"])]
            max_kappa = float(np.max(kappas)) if kappas else np.nan
            r_lows = [r["min_r_low"] for r in runs if np.isfinite(r["min_r_low"])]
            min_r_low = float(np.min(r_lows)) if r_lows else np.nan
            r_ups = [r["max_r_up"] for r in runs if np.isfinite(r["max_r_up"])]
            max_r_up = float(np.max(r_ups)) if r_ups else np.nan

            results[name]["time"].append(avg_time)
            results[name]["kappa"].append(max_kappa)
            results[name]["iters"].append(avg_iters)
            results[name]["stag"].append(avg_stag)
            results[name]["skip"].append(avg_skip)

            k_str = f"{max_kappa:.2e}" if np.isfinite(max_kappa) else "---"
            rl_str = f"{min_r_low:.1e}" if np.isfinite(min_r_low) else "---"
            ru_str = f"{max_r_up:.1e}" if np.isfinite(max_r_up) else "---"
            print(
                f"{name:18s} | t={avg_time:6.2f}s | it={avg_iters:6.1f} "
                f"| f={avg_f:7.2f} | stag={avg_stag:5.1f} | kap={k_str:>8s} "
                f"| r_lo={rl_str:>7s} | r_up={ru_str:>7s} | skip={avg_skip:4.1f}%"
            )

    # -------------------------------------------------------------------------
    # Matplotlib Plots: Wall-Clock Time & Peak Empirical Condition Number
    # -------------------------------------------------------------------------
    dims = [3 * N_a for N_a in cluster_sizes]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    for name, _ in methods:
        ax.plot(dims, results[name]["time"], marker="o", linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Ambient dimension $n = 3N_a$")
    ax.set_ylabel("Avg. wall-clock time (s)")
    ax.set_title("3D Lennard–Jones: Wall-Clock Time")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    ax = axes[1]
    for name, key in methods:
        if key == "hzcg":
            continue
        ax.plot(dims, results[name]["kappa"], marker="s", linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Ambient dimension $n = 3N_a$")
    ax.set_ylabel(r"$\max_k \, \kappa_2(H_{k+1})$")
    ax.set_title("3D Lennard–Jones: Peak Empirical Condition Number")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig("lj_benchmark_results.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()