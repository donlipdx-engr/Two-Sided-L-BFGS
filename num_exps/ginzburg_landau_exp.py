import time
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. 2D Ginzburg-Landau Superconducting Vortex Lattice (Link Variables)
# =============================================================================
class GinzburgLandau2D:
    """
    Discretized 2D Ginzburg-Landau functional on [0, L]^2 with uniform N x N
    grid and gauge-invariant link variables (Peierls substitution).
    Landau gauge: A = (0, B * x), uniform magnetic field B = 2*pi*n_v / L^2.
    """
    def __init__(self, N: int, L: float = 10.0, kappa_gl: float = 2.0, n_vortices: int = 2):
        self.N = N
        self.L = L
        self.h = L / N
        self.kappa_gl = kappa_gl
        self.n_vortices = n_vortices
        self.n = 2 * N * N

        # Magnetic field quantized to n_vortices flux quanta on [0, L]^2
        self.B = 2.0 * np.pi * n_vortices / (L * L)

        # Grid coordinates x_j = j*h, y_l = l*h
        x = np.arange(N) * self.h
        y = np.arange(N) * self.h
        X, Y = np.meshgrid(x, y, indexing="ij")

        # Link variables in Landau gauge A = (0, B * x)
        self.Ux = np.ones((N, N), dtype=np.complex128)
        self.Uy = np.exp(-1j * self.h * self.B * X)

        # Quasi-periodic boundary twist factor for x_{N,l} = exp(i * B * L * y_l) * psi_{0,l}
        self.bx_phase = np.exp(1j * self.B * L * y)  # shape (N,)

    def _unpack(self, vec: np.ndarray) -> np.ndarray:
        N = self.N
        u = vec[: N * N].reshape(N, N)
        v = vec[N * N :].reshape(N, N)
        return u + 1j * v

    def _pack(self, psi: np.ndarray) -> np.ndarray:
        return np.concatenate([psi.real.ravel(), psi.imag.ravel()])

    def energy_and_grad(self, vec: np.ndarray):
        N, h = self.N, self.h
        psi = self._unpack(vec)

        # Quasi-periodic shifted neighbors
        # +x neighbor: j+1 (at j=N-1, wrap to j=0 with phase exp(i B L y))
        psi_xp = np.empty_like(psi)
        psi_xp[:-1, :] = psi[1:, :]
        psi_xp[-1, :] = psi[0, :] * self.bx_phase

        # -x neighbor: j-1 (at j=0, wrap to j=N-1 with phase exp(-i B L y))
        psi_xm = np.empty_like(psi)
        psi_xm[1:, :] = psi[:-1, :]
        psi_xm[0, :] = psi[-1, :] * np.conj(self.bx_phase)

        # +y and -y neighbors (periodic in y under Landau gauge)
        psi_yp = np.roll(psi, -1, axis=1)
        psi_ym = np.roll(psi, 1, axis=1)

        # Incoming link variables
        Ux_m = np.roll(self.Ux, 1, axis=0)
        Uy_m = np.roll(self.Uy, 1, axis=1)

        # Kinetic and potential energy
        dx = self.Ux * psi_xp - psi
        dy = self.Uy * psi_yp - psi
        abs2 = psi.real * psi.real + psi.imag * psi.imag
        e_kin = 0.5 * np.sum(dx.real * dx.real + dx.imag * dx.imag + dy.real * dy.real + dy.imag * dy.imag)
        e_pot = 0.25 * (h * h) * (self.kappa_gl ** 2) * np.sum((abs2 - 1.0) ** 2)
        f_val = float(e_kin + e_pot)

        # Exact analytical gradient (eq:gl_gradient)
        g_kin = 4.0 * psi - self.Ux * psi_xp - np.conj(Ux_m) * psi_xm - self.Uy * psi_yp - np.conj(Uy_m) * psi_ym
        g_pot = (h * h) * (self.kappa_gl ** 2) * (abs2 - 1.0) * psi
        grad = self._pack(g_kin + g_pot)
        return f_val, grad


def verify_gradient(prob: GinzburgLandau2D, seed: int = 0, eps: float = 1e-6):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.5, size=prob.n)
    _, g_ana = prob.energy_and_grad(x)
    idx = rng.choice(prob.n, size=min(10, prob.n), replace=False)
    max_err = 0.0
    for i in idx:
        e = np.zeros_like(x)
        e[i] = eps
        fp, _ = prob.energy_and_grad(x + e)
        fm, _ = prob.energy_and_grad(x - e)
        g_fd = (fp - fm) / (2.0 * eps)
        max_err = max(max_err, abs(g_ana[i] - g_fd) / max(1.0, abs(g_ana[i])))
    print(f"[Grad Check N={prob.N}] max relative error = {max_err:.3e}")


# =============================================================================
# 2. Strong Wolfe Line Search
# =============================================================================
def strong_wolfe_line_search(
    func, x, f0, g0, p, c1=1e-4, c2=0.9, alpha_init=1.0, alpha_max=1e4, max_evals=25
):
    dg0 = float(np.dot(g0, p))
    if dg0 >= 0.0:
        return 0.0, f0, g0, 0, True

    evals = 0

    def zoom(a_lo, a_hi, f_lo, dg_lo):
        nonlocal evals
        while evals < max_evals:
            a_j = 0.5 * (a_lo + a_hi)
            f_j, g_j = func(x + a_j * p)
            evals += 1
            if (f_j > f0 + c1 * a_j * dg0) or (f_j >= f_lo):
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
        if (f_curr > f0 + c1 * a_curr * dg0) or (f_curr >= f_prev and i > 1):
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
# 3. Two-Loop Recursion + Compact O(m^3) Condition Number kappa_2(H_{k+1})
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
    """
    Exact Euclidean condition number kappa_2(H_{k+1}) computed in O(m^3)
    by forming the restriction of H_{k+1} to span(S, Y) via orthonormal basis Q.
    """
    d = len(S)
    if d == 0:
        return 1.0
    cols = S + Y
    A = np.column_stack(cols)
    Q, _ = np.linalg.qr(A, mode="reduced")
    r_dim = Q.shape[1]
    H_sub = np.empty((r_dim, r_dim))
    for j in range(r_dim):
        h_qj = two_loop_recursion(Q[:, j], S, Y, gamma)
        H_sub[:, j] = Q.T @ h_qj
    H_sub = 0.5 * (H_sub + H_sub.T)
    eigs_sub = np.linalg.eigvalsh(H_sub)
    # Orthogonal complement eigenvalues are identically equal to gamma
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
    tol=1e-8, max_iter=5000, c1=1e-4, c2=0.9, max_ls=25, compute_kappa=True
):
    x = x0.copy()
    f, g = prob.energy_and_grad(x)
    g0_norm = np.linalg.norm(g)
    stop_tol = tol * max(1.0, g0_norm)

    S, Y = [], []
    gamma = 1.0
    n_stag = 0
    total_evals = 1
    last_skip = -1
    max_kappa = 1.0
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

        s = alpha * p
        y = g_new - g
        s_norm2 = float(np.dot(s, s))
        y_norm2 = float(np.dot(y, y))
        sy = float(np.dot(s, y))

        accept = False
        if variant == "os":
            accept = sy > 1e-16
        elif variant == "lf":
            g_norm = np.linalg.norm(g)
            accept = (s_norm2 > 0.0) and (sy / s_norm2 >= eps * g_norm)
        elif variant == "two_sided":
            if sy > 0.0 and s_norm2 > 0.0:
                r_low = sy / s_norm2
                r_up = y_norm2 / sy
                accept = (r_low >= eps) and (r_up <= M)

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
            last_skip = k

        if compute_kappa:
            max_kappa = max(max_kappa, lbfgs_condition_number(S, Y, gamma))

        x, f, g = x + s, f_new, g_new

    elapsed = time.perf_counter() - t0
    return {
        "time": elapsed,
        "iters": k,
        "evals": total_evals,
        "n_stag": n_stag,
        "max_kappa": max_kappa if compute_kappa else np.nan,
        "last_skip": last_skip,
        "final_grad": float(np.linalg.norm(g)),
        "final_f": f,
    }


def run_hzcg(prob, x0, tol=1e-8, max_iter=5000, c1=1e-4, c2=0.9, max_ls=25):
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

        d = -g_new + beta_k * d
        x, f, g = x + alpha * d, f_new, g_new

    elapsed = time.perf_counter() - t0
    return {
        "time": elapsed,
        "iters": k,
        "evals": total_evals,
        "n_stag": n_stag,
        "max_kappa": np.nan,
        "last_skip": -1,
        "final_grad": float(np.linalg.norm(g)),
        "final_f": f,
    }


# =============================================================================
# 5. Benchmark Runner & Matplotlib Plots
# =============================================================================
def main():
    # Use mesh_sizes = [64, 128, 256]
    mesh_sizes = [64, 128, 256]
    methods = [
        ("L-BFGS (OS)", "os"),
        ("L-BFGS (LF)", "lf"),
        ("HZ-CG", "hzcg"),
        ("Two-Sided L-BFGS", "two_sided"),
    ]

    results = {name: {"time": [], "kappa": [], "iters": [], "stag": []} for name, _ in methods}

    for N in mesh_sizes:
        prob = GinzburgLandau2D(N=N, L=10.0, kappa_gl=2.0, n_vortices=2)
        if N == mesh_sizes[0]:
            verify_gradient(prob)

        rng = np.random.default_rng(42)
        x0 = rng.normal(loc=0.5, scale=0.3, size=prob.n)

        print(f"\n=== Mesh N={N} (n={prob.n}) ===")
        for name, key in methods:
            if key == "hzcg":
                res = run_hzcg(prob, x0)
            else:
                res = run_lbfgs(prob, x0, variant=key, m=10, eps=1e-6, M=1e6)
            results[name]["time"].append(res["time"])
            results[name]["kappa"].append(res["max_kappa"])
            results[name]["iters"].append(res["iters"])
            results[name]["stag"].append(res["n_stag"])
            k_str = f"{res['max_kappa']:.2e}" if np.isfinite(res["max_kappa"]) else "---"
            print(
                f"{name:18s} | time={res['time']:7.3f}s | iters={res['iters']:4d} "
                f"| stag={res['n_stag']:3d} | max_kappa={k_str:>10s} | last_skip={res['last_skip']}"
            )

    # -------------------------------------------------------------------------
    # Matplotlib Plots: Wall-Clock Time & Peak Empirical Condition Number
    # -------------------------------------------------------------------------
    dims = [2 * N * N for N in mesh_sizes]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Plot 1: Wall-clock time vs. ambient dimension n
    ax = axes[0]
    for name, _ in methods:
        ax.plot(dims, results[name]["time"], marker="o", linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Ambient dimension $n = 2N^2$")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Wall-Clock Convergence Time")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    # Plot 2: Peak empirical condition number max_k kappa_2(H_{k+1})
    ax = axes[1]
    for name, key in methods:
        if key == "hzcg":
            continue
        ax.plot(dims, results[name]["kappa"], marker="s", linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Ambient dimension $n = 2N^2$")
    ax.set_ylabel(r"$\max_k \, \kappa_2(H_{k+1})$")
    ax.set_title("Peak Empirical Condition Number")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig("gl_benchmark_results.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()